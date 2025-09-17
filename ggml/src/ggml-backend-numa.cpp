#include "ggml-backend-numa.h"
#include "ggml.h"
#include <numa.h>
#include <numaif.h>
#include <pthread.h>
#include <sched.h>
#include <vector>
#include <thread>
#include <atomic>
#include <cstring>
#include <iostream>
#include <fstream>
#include <map>
#include <set>
#include <algorithm>

// ========= 工具函数 =========

static int read_topology(const std::string& cpu_path, const char* file) {
    std::ifstream ifs(cpu_path + "/" + file);
    int value;
    return ifs >> value ? value : -1;
}

static void bind_to_cpu(int cpu_id) {
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(cpu_id, &cpuset);
    if (sched_setaffinity(0, sizeof(cpu_set_t), &cpuset) == -1) {
        perror("sched_setaffinity failed");
    }
}

static void set_numa_mempolicy(int node_id) {
    struct bitmask* mask = numa_allocate_nodemask();
    numa_bitmask_setbit(mask, node_id);
    if (set_mempolicy(MPOL_BIND, mask->maskp, mask->size) == -1) {
        fprintf(stderr, "set_mempolicy failed for node %d\n", node_id);
    }
    numa_free_nodemask(mask);
}

// ========= 线程状态 =========

enum class ThreadStatus {
    WAITING,
    WORKING,
    EXIT
};

struct A_ThreadState {
    std::atomic<int> curr{0};
    int end = 0;
    std::atomic<ThreadStatus> status{ThreadStatus::WAITING};
};

// ========= NUMA 后端上下文 =========

struct ggml_backend_numa_context {
    int node = 0;
    int max_threads = 0;

    std::vector<std::thread> workers;
    std::vector<A_ThreadState*> thread_state;

    // 拓扑信息
    int num_cpus = 0;
    int numa_nodes = 0;
    std::vector<int> cpu_to_node; // cpu_id -> node_id
    std::vector<int> node_to_first_cpu; // node_id -> first cpu in that node

    // 任务函数
    std::function<void(int)> compute_func;

    ~ggml_backend_numa_context() {
        for (int i = 0; i < max_threads; ++i) {
            if (thread_state[i]) {
                thread_state[i]->status.store(ThreadStatus::EXIT, std::memory_order_release);
            }
        }
        for (auto& w : workers) {
            if (w.joinable()) w.join();
        }
        for (auto* ts : thread_state) {
            delete ts;
        }
    }

    void init_topology() {
        fprintf(stderr, "[NUMA] init_topology start\n");

        num_cpus = numa_num_configured_cpus();
        numa_nodes = numa_max_node() + 1;
        fprintf(stderr, "[NUMA] num_cpus=%d, numa_nodes=%d\n", num_cpus, numa_nodes);

        cpu_to_node.resize(num_cpus);
        node_to_first_cpu.resize(numa_nodes, -1);

        // 读取每个 CPU 所属的 NUMA node
        for (int i = 0; i < num_cpus; ++i) {
            int node = numa_node_of_cpu(i);
            cpu_to_node[i] = node;
            if (node >= 0 && node < numa_nodes && node_to_first_cpu[node] == -1) {
                node_to_first_cpu[node] = i;
            }
        }

        // 如果环境变量指定 node，就用它
        if (const char* p = getenv("GGML_NUMA_NODE")) {
            node = atoi(p);
        }

        // 默认线程数 = 该 node 上的 CPU 数
        int cpus_in_node = 0;
        for (int i = 0; i < num_cpus; ++i) {
            if (cpu_to_node[i] == node) ++cpus_in_node;
        }
        max_threads = cpus_in_node > 0 ? cpus_in_node : 1;

        // 创建线程状态
        thread_state.resize(max_threads);
        for (int i = 0; i < max_threads; ++i) {
            thread_state[i] = new A_ThreadState();
        }

        // 启动工作线程，绑定到该 node 的 CPU
        workers.reserve(max_threads);
        int cpu_idx = 0;
        for (int i = 0; i < num_cpus && cpu_idx < max_threads; ++i) {
            if (cpu_to_node[i] == node) {
                workers.emplace_back(&ggml_backend_numa_context::worker_thread, this, cpu_idx, i);
                ++cpu_idx;
            }
        }

        fprintf(stderr, "[NUMA] Backend initialized on node %d with %d threads\n", node, max_threads);
    }

    void worker_thread(int thread_id, int cpu_id) {
        // 绑定 CPU 和内存策略
        bind_to_cpu(cpu_id);
        set_numa_mempolicy(node);

        while (true) {
            ThreadStatus status = thread_state[thread_id]->status.load(std::memory_order_acquire);
            if (status == ThreadStatus::WORKING) {
                process_tasks(thread_id);
            } else if (status == ThreadStatus::EXIT) {
                break;
            } else {
                std::this_thread::yield();
            }
        }
    }

    void process_tasks(int thread_id) {
        while (true) {
            int task_id = thread_state[thread_id]->curr.fetch_add(1, std::memory_order_acq_rel);
            if (task_id >= thread_state[thread_id]->end) break;
            if (compute_func) compute_func(task_id);
        }

        // 简单 work-stealing：尝试偷同 node 其他线程的任务（可选，先不实现复杂版）
        // LKTransformer 有跨线程偷，我们先专注基础功能

        thread_state[thread_id]->status.store(ThreadStatus::WAITING, std::memory_order_release);
    }

    void do_work(int nth, std::function<void(int)> func) {
        compute_func = std::move(func);

        int base = nth / max_threads;
        int remain = nth % max_threads;

        int begin = 0, end = 0;
        for (int i = 0; i < max_threads; ++i) {
            begin = end;
            end = begin + base + (i < remain);
            if (begin < end) {
                thread_state[i]->curr.store(begin, std::memory_order_relaxed);
                thread_state[i]->end = end;
                thread_state[i]->status.store(ThreadStatus::WORKING, std::memory_order_release);
            } else {
                thread_state[i]->status.store(ThreadStatus::WAITING, std::memory_order_release);
            }
        }

        // 等待所有线程完成
        for (int i = 0; i < max_threads; ++i) {
            while (thread_state[i]->status.load(std::memory_order_acquire) == ThreadStatus::WORKING) {
                std::this_thread::yield();
            }
        }
    }
};

// ========== Buffer 实现（基本不变） ==========

static const char * numa_buf_name(const ggml_backend_buffer_t) { return "NUMA"; }
static void numa_buf_free(ggml_backend_buffer_t buf) {
    numa_free(buf->context, buf->size);
}
static void * numa_buf_get_base(ggml_backend_buffer_t buf) {
    return (char *)buf->context;
}
static void numa_buf_init_tensor(ggml_backend_buffer_t buf, struct ggml_tensor * tensor) {
    GGML_UNUSED(buf); GGML_UNUSED(tensor);
}
static void numa_buf_memset_tensor(ggml_backend_buffer_t buf, struct ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    memset((char *)tensor->data + offset, value, size);
    GGML_UNUSED(buf);
}
static void numa_buf_set_tensor(ggml_backend_buffer_t buf, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    memcpy((char *)tensor->data + offset, data, size);
    GGML_UNUSED(buf);
}
static void numa_buf_get_tensor(ggml_backend_buffer_t buf, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    memcpy(data, (const char *)tensor->data + offset, size);
    GGML_UNUSED(buf);
}
static bool numa_buf_cpy_tensor(ggml_backend_buffer_t buf, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    if (ggml_backend_buffer_is_host(src->buffer)) {
        memcpy(dst->data, src->data, ggml_nbytes(src));
        return true;
    }
    return false;
    GGML_UNUSED(buf);
}
static void numa_buf_clear(ggml_backend_buffer_t buf, uint8_t value) {
    memset(buf->context, value, buf->size);
}

static struct ggml_backend_buffer_i numa_buffer_i = {
    .get_name      = numa_buf_name,
    .free_buffer   = numa_buf_free,
    .get_base      = numa_buf_get_base,
    .init_tensor   = numa_buf_init_tensor,
    .memset_tensor = numa_buf_memset_tensor,
    .set_tensor    = numa_buf_set_tensor,
    .get_tensor    = numa_buf_get_tensor,
    .cpy_tensor    = numa_buf_cpy_tensor,
    .clear         = numa_buf_clear,
    .reset         = [](ggml_backend_buffer_t buf) { GGML_UNUSED(buf); },
};

static ggml_backend_buffer_t numa_buf_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    int node = (int)(intptr_t)buft->context;
    void * base = numa_alloc_onnode(size, node);
    if (!base) {
        fprintf(stderr, "[NUMA] Failed to allocate %zu bytes on node %d\n", size, node);
        return nullptr;
    }
    fprintf(stderr, "[NUMA] alloc %zu bytes on node %d\n", size, node);
    return ggml_backend_buffer_init(buft, numa_buffer_i, base, size);
}

static const char * numa_buft_name(const ggml_backend_buffer_type_t) { return "NUMA"; }
static size_t numa_buft_get_alignment(ggml_backend_buffer_type_t buft) {
    return 64;
    GGML_UNUSED(buft);
}
static size_t numa_buft_get_max_size(ggml_backend_buffer_type_t buft) {
    return SIZE_MAX;
    GGML_UNUSED(buft);
}
static size_t numa_buft_get_alloc_size(ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor) {
    return ggml_nbytes(tensor);
    GGML_UNUSED(buft);
}
static bool numa_buft_is_host(ggml_backend_buffer_type_t buft) {
    return true;
    GGML_UNUSED(buft);
}

static struct ggml_backend_buffer_type_i numa_buft_i = {
    .get_name        = numa_buft_name,
    .alloc_buffer    = numa_buf_alloc,
    .get_alignment   = numa_buft_get_alignment,
    .get_max_size    = numa_buft_get_max_size,
    .get_alloc_size  = numa_buft_get_alloc_size,
    .is_host         = numa_buft_is_host,
};

static struct ggml_backend_buffer_type numa_buft = {
    .iface = numa_buft_i,
    .context = (void *)(intptr_t)0,
};

// ========== 后端实现 ==========

extern "C" bool ggml_compute_forward_wrapper_simple(struct ggml_tensor * tensor);

static const char * numa_name(const ggml_backend_t) { return "NUMA"; }
static void numa_free(ggml_backend_t backend) {
    auto * ctx = (ggml_backend_numa_context *)backend->context;
    delete ctx;
    free(backend);
}

static enum ggml_status numa_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    auto * ctx = (ggml_backend_numa_context *)backend->context;

    // 对每个节点，分发给线程计算
    ctx->do_work(cgraph->n_nodes, [cgraph](int i) {
        struct ggml_tensor * node = cgraph->nodes[i];
        if (ggml_is_noop(node)) return;
        // 调用官方 compute forward（单节点计算）
        ggml_compute_forward_wrapper_simple(node);
    });

    return GGML_STATUS_SUCCESS;
}

static ggml_backend_buffer_type_t numa_get_default_buffer_type(ggml_backend_t backend) {
    GGML_UNUSED(backend);
    return ggml_backend_numa_buffer_type();
}

static bool numa_supports_op(ggml_backend_t backend, const struct ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_CPY:
            return op->type != GGML_TYPE_IQ2_XXS &&
                   op->type != GGML_TYPE_IQ2_XS  &&
                   op->type != GGML_TYPE_IQ1_S   &&
                   op->type != GGML_TYPE_IQ1_M;
        default:
            return true;
    }
    GGML_UNUSED(backend);
}

static bool numa_supports_buft(ggml_backend_t backend, ggml_backend_buffer_type_t buft) {
    return buft == ggml_backend_numa_buffer_type();
    GGML_UNUSED(backend);
}

static struct ggml_backend_i numa_backend_i = {
    .get_name                = numa_name,
    .free                    = numa_free,
    .get_default_buffer_type = numa_get_default_buffer_type,
    .set_tensor_async        = nullptr,
    .get_tensor_async        = nullptr,
    .cpy_tensor_async        = nullptr,
    .synchronize             = nullptr,
    .graph_plan_create       = nullptr,
    .graph_plan_free         = nullptr,
    .graph_plan_update       = nullptr,
    .graph_plan_compute      = nullptr,
    .graph_compute           = numa_compute,
    .supports_op             = numa_supports_op,
    .supports_buft           = numa_supports_buft,
    .offload_op              = nullptr,
    .event_new               = nullptr,
    .event_free              = nullptr,
    .event_record            = nullptr,
    .event_wait              = nullptr,
    .event_synchronize       = nullptr,
};

extern "C" {

ggml_backend_t ggml_backend_numa_init(const char * params, void * user_data) {
    fprintf(stderr, "[NUMA] init called\n");
    (void)params; (void)user_data;
    if (numa_available() < 0) {
        fprintf(stderr, "[NUMA] numa_available < 0, returning nullptr\n");
        return nullptr;
    }

    auto * ctx = new ggml_backend_numa_context();
    fprintf(stderr, "[NUMA] context created\n");

    ctx->init_topology();
    fprintf(stderr, "[NUMA] init_topology done, max_threads=%d\n", ctx->max_threads);

    if (ctx->max_threads <= 0) {
        fprintf(stderr, "[NUMA] max_threads <= 0, aborting\n");
        delete ctx;
        return nullptr;
    }

    ggml_backend_t backend = (ggml_backend_t)malloc(sizeof(struct ggml_backend));
    if (!backend) {
        fprintf(stderr, "[NUMA] malloc failed\n");
        delete ctx;
        return nullptr;
    }
    *backend = (struct ggml_backend){
        .iface = numa_backend_i,
        .context = ctx
    };
    fprintf(stderr, "[NUMA] init success\n");
    return backend;
}

ggml_backend_buffer_type_t ggml_backend_numa_buffer_type(void) {
    fprintf(stderr, "[NUMA] buffer_type called, numa_available=%d\n", numa_available());
    if (numa_available() < 0) {
        fprintf(stderr, "[NUMA] numa_available < 0, returning nullptr\n");
        return nullptr;
    }
    if (auto *p = getenv("GGML_NUMA_NODE")) {
        int node = atoi(p);
        fprintf(stderr, "[NUMA] GGML_NUMA_NODE=%s -> node=%d\n", p, node);
        numa_buft.context = (void *)(intptr_t)node;
    }
    fprintf(stderr, "[NUMA] returning &numa_buft\n");
    return &numa_buft;
}

} // extern "C"