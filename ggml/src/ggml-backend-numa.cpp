#include "ggml-backend-numa.h"
#include "ggml.h"
#include "ggml-backend-impl.h"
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
#include <mutex>
#include <memory>

#define GGML_OBJECT_SIZE (16 * 1024)

#include <atomic>

typedef bool (*ggml_abort_callback)(void * data);

struct ggml_compute_state_shared {
    const struct ggml_cgraph * cgraph;
    const struct ggml_cplan * cplan;

    int n_threads;

    // synchronization primitives
    std::atomic<int> n_barrier;
    std::atomic<int> n_barrier_passed;

    ggml_abort_callback abort_callback;
    void * abort_callback_data;

    std::atomic<int> current_chunk;

    enum ggml_status ec;
};

static ggml_guid_t ggml_backend_numa_guid(void) {
    static ggml_guid guid = {
        0x9e, 0x23, 0xfa, 0x4f, 0x8c, 0xe1, 0x4f, 0xd0,
        0xa9, 0x5a, 0x4b, 0x1a, 0x8f, 0x3e, 0x17, 0x42
    };
    return &guid;
}

thread_local int current_numa_node = -1;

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
    int thread_id = 0;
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
    std::function<void(int, int)> current_compute_func;   // 第二参数 = thread_id
    std::mutex work_mutex; // 可选：保护函数切换（如果未来支持并发图）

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

        // 读取每个 CPU 的 NUMA node
        for (int i = 0; i < num_cpus; ++i) {
            int node_id = numa_node_of_cpu(i);
            cpu_to_node[i] = node_id;
            if (node_id >= 0 && node_id < numa_nodes && node_to_first_cpu[node_id] == -1) {
                node_to_first_cpu[node_id] = i;
            }
        }

        // 从 LK_THREADS 获取线程数
        int num_threads = num_cpus / 2; // 默认值
        const char* env_threads = getenv("LK_THREADS");
        if (env_threads != nullptr) {
            bool is_valid = true;
            for (const char* p = env_threads; *p != '\0'; ++p) {
                if (!std::isdigit(static_cast<unsigned char>(*p))) {
                    is_valid = false;
                    break;
                }
            }
            if (is_valid) {
                num_threads = std::atoi(env_threads);
                fprintf(stderr, "[NUMA] Using LK_THREADS=%d\n", num_threads);
            }
        }

        // 限制最大线程数
        max_threads = num_threads < numa_nodes ? numa_nodes : num_threads;
        max_threads = max_threads > num_cpus - 2 ? num_cpus - 2 : max_threads;

        // 创建线程状态
        thread_state.resize(max_threads);
        for (int i = 0; i < max_threads; ++i) {
            thread_state[i] = new A_ThreadState();
        }

        // 按 node 分配线程
        std::vector<std::vector<int>> node_cpus(numa_nodes);
        for (int i = 0; i < num_cpus; ++i) {
            int node_id = cpu_to_node[i];
            if (node_id >= 0 && node_id < numa_nodes) {
                node_cpus[node_id].push_back(i);
            }
        }

        workers.reserve(max_threads);
        int tid = 0;
        int base = max_threads / numa_nodes;
        int remain = max_threads % numa_nodes;

        for (int nid = 0; nid < numa_nodes && tid < max_threads; ++nid) {
            int n = base + (nid < remain);
            int n_assigned = 0;
            for (int cpu_id : node_cpus[nid]) {
                if (n_assigned >= n || tid >= max_threads) break;
                fprintf(stderr, "[NUMA] Creating worker thread %d on CPU %d (node %d)\n", tid, cpu_id, nid);
                workers.emplace_back(&ggml_backend_numa_context::worker_thread, this, tid, cpu_id);
                tid++;
                n_assigned++;
            }
        }

        fprintf(stderr, "[NUMA] Backend initialized with %d threads across %d nodes\n", max_threads, numa_nodes);
    }

    void worker_thread(int thread_id, int cpu_id) {
        current_numa_node = numa_node_of_cpu(cpu_id);
        if (current_numa_node < 0) current_numa_node = 0;

        fprintf(stderr, "[NUMA] Worker thread %d started, binding to CPU %d, node %d\n", thread_id, cpu_id, current_numa_node);

        bind_to_cpu(cpu_id);
        set_numa_mempolicy(current_numa_node);

        auto last_work_time = std::chrono::steady_clock::now();

        while (true) {
            ThreadStatus status = thread_state[thread_id]->status.load(std::memory_order_acquire);
            if (status == ThreadStatus::WORKING) {
                process_tasks(thread_id);
                last_work_time = std::chrono::steady_clock::now(); // 重置空闲计时
            } else if (status == ThreadStatus::EXIT) {
                break;
            } else {
                // 智能等待：忙等 50ms，之后 sleep 降低功耗
                auto now = std::chrono::steady_clock::now();
                auto idle_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - last_work_time).count();

                if (idle_ms < 50) {
                    std::this_thread::yield();
                } else {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
            }
        }
    }

    void process_tasks(int thread_id) {
        while (true) {
            int task_id = thread_state[thread_id]->curr.fetch_add(1, std::memory_order_acq_rel);
            if (task_id >= thread_state[thread_id]->end) break;

            // 调用 ctx 中保存的函数 —— 真正在 worker 线程中执行！
            if (current_compute_func) {
                current_compute_func(task_id, thread_id);   // 把 thread_id 带上
                //fprintf(stderr, "[NUMA] Thread %d processing task %d, func=%s\n", thread_id, task_id, current_compute_func ? "set" : "NULL");
            }
        }
        thread_state[thread_id]->status.store(ThreadStatus::WAITING, std::memory_order_release);
    }

    // 1. 改签名
    void do_work(int nth, std::function<void(int, int)> func) {
        {
            std::lock_guard<std::mutex> lock(work_mutex);
            current_compute_func = [func](int task_id, int t) {
                func(task_id, t);
            };
        }

        if (nth == 1) {
            // 特殊模式：所有线程一起执行同一个任务（task_id=0）
            for (int i = 0; i < max_threads; ++i) {
                thread_state[i]->curr.store(0, std::memory_order_relaxed);
                thread_state[i]->end = 1; // 只执行一次
                thread_state[i]->thread_id = i;
                thread_state[i]->status.store(ThreadStatus::WORKING, std::memory_order_release);
            }
        } else {
            // 原逻辑：分多个任务
            int base = nth / max_threads;
            int remain = nth % max_threads;
            int begin = 0, end = 0;
            for (int i = 0; i < max_threads; ++i) {
                begin = end;
                end = begin + base + (i < remain);
                if (begin < end) {
                    thread_state[i]->curr.store(begin, std::memory_order_relaxed);
                    thread_state[i]->end = end;
                    thread_state[i]->thread_id = i;
                    thread_state[i]->status.store(ThreadStatus::WORKING, std::memory_order_release);
                } else {
                    thread_state[i]->status.store(ThreadStatus::WAITING, std::memory_order_release);
                }
            }
        }

        // 等待全部结束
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
    numa_buf_name,
    numa_buf_free,
    numa_buf_get_base,
    numa_buf_init_tensor,
    numa_buf_memset_tensor,
    numa_buf_set_tensor,
    numa_buf_get_tensor,
    numa_buf_cpy_tensor,
    numa_buf_clear,
    [](ggml_backend_buffer_t buf) { GGML_UNUSED(buf); }
};

static ggml_backend_buffer_t numa_buf_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    // 使用当前线程的本地 NUMA node
    int node = current_numa_node;
    if (node < 0) {
        // 如果不在 worker 线程中，从环境变量获取
        if (const char* p = getenv("GGML_NUMA_NODE")) {
            node = atoi(p);
        } else {
            node = 0;
        }
    }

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
    numa_buft_name,
    numa_buf_alloc,
    numa_buft_get_alignment,
    numa_buft_get_max_size,
    numa_buft_get_alloc_size,
    numa_buft_is_host,
};

static struct ggml_backend_buffer_type * get_numa_buft(int node) {
    static struct ggml_backend_buffer_type the_buft = {
        numa_buft_i,
        nullptr
    };
    the_buft.context = (void *)(intptr_t)node;
    return &the_buft;
}

// ========== 后端实现 ==========

extern "C" bool ggml_compute_forward_wrapper_simple(struct ggml_tensor * tensor);
extern "C" {
bool ggml_compute_forward_wrapper_multi(struct ggml_tensor * tensor,
                                        int ith, int nth,
                                        void * wdata, size_t wsize);
}
extern "C" {
bool ggml_compute_forward_pool(
        struct ggml_tensor * tensor,
        int ith, int nth,
        struct ggml_compute_state_shared * shared,
        void * wdata, size_t wsize);
}
static const char * numa_name(const ggml_backend_t) { return "NUMA"; }
static void numa_free(ggml_backend_t backend) {
    auto * ctx = (ggml_backend_numa_context *)backend->context;
    delete ctx;
    free(backend);
}

static enum ggml_status numa_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    auto * ctx = (ggml_backend_numa_context *)backend->context;

    /* 线程局部工作缓冲区 */
    thread_local std::vector<uint8_t> tl_work_buf;

    /* 遍历每个节点，用所有线程并行计算它 */
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        struct ggml_tensor * node = cgraph->nodes[i];
        if (ggml_is_noop(node)) continue;

        /* 手动分配 shared 状态，避免 atomic 的拷贝/移动问题 */
        auto shared_ptr = std::shared_ptr<ggml_compute_state_shared>(new ggml_compute_state_shared);
        shared_ptr->cgraph = cgraph;
        shared_ptr->cplan = nullptr;
        shared_ptr->n_threads = ctx->max_threads;
        shared_ptr->n_barrier = 0;
        shared_ptr->n_barrier_passed = 0;
        shared_ptr->abort_callback = nullptr;
        shared_ptr->abort_callback_data = nullptr;
        shared_ptr->current_chunk = 0;
        shared_ptr->ec = GGML_STATUS_SUCCESS;

        /* 预估工作缓冲区大小 */
        size_t need = ggml_nbytes(node) + sizeof(ggml_tensor) + 65536;
        if (tl_work_buf.size() < need) {
            tl_work_buf.resize(need);
        }

        size_t work_size = tl_work_buf.size();
        uint8_t* work_data = tl_work_buf.data();

        /* 启动所有线程并行计算这个节点 */
        ctx->do_work(1, [node, shared_ptr, work_data, work_size, ctx](int dummy_task_id, int thread_id) {
            GGML_UNUSED(dummy_task_id);

            if (!node) {
                fprintf(stderr, "[NUMA] ERROR: node is null in thread %d\n", thread_id);
                return;
            }

            int ith = thread_id;
            int nth = ctx->max_threads;

            ggml_compute_forward_pool(
                node,
                ith, nth,
                shared_ptr.get(),    // 👈 shared_ptr 保证生命周期
                work_data,           // 👈 避免捕获 tl_work_buf 引用
                work_size);
        });
    }

    return GGML_STATUS_SUCCESS;
}

static ggml_backend_buffer_type_t numa_get_default_buffer_type(ggml_backend_t backend) {
    GGML_UNUSED(backend);
    return ggml_backend_numa_buffer_type();
}

static bool numa_supports_op(ggml_backend_t backend, const struct ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_CPY:
            return
                op->type != GGML_TYPE_IQ2_XXS &&
                op->type != GGML_TYPE_IQ2_XS  &&
                op->type != GGML_TYPE_IQ1_S   &&
                op->type != GGML_TYPE_IQ1_M; // missing type_traits.from_float
        case GGML_OP_MUL_MAT:
            return true;
            //return op->src[1]->type == GGML_TYPE_F32 || op->src[1]->type == ggml_internal_get_type_traits(op->src[0]->type).vec_dot_type;
        default:
            return true;
    }

    GGML_UNUSED(backend);
}


static bool numa_supports_buft(ggml_backend_t backend, ggml_backend_buffer_type_t buft) {
    /* 只接受自己的 NUMA buffer，拒绝 CPU buffer */
    return buft == ggml_backend_numa_buffer_type();
    GGML_UNUSED(backend);
}

static struct ggml_backend_i numa_backend_i = {
    numa_name,
    numa_free,
    numa_get_default_buffer_type,
    nullptr, // set_tensor_async
    nullptr, // get_tensor_async
    nullptr, // cpy_tensor_async
    nullptr, // synchronize
    nullptr, // graph_plan_create
    nullptr, // graph_plan_free
    nullptr, // graph_plan_update
    nullptr, // graph_plan_compute
    numa_compute,
    numa_supports_op,
    numa_supports_buft,
    nullptr, // offload_op
    nullptr, // event_new
    nullptr, // event_free
    nullptr, // event_record
    nullptr, // event_wait
    nullptr  // event_synchronize
};

extern "C" {

static std::mutex global_numa_backend_mutex;

ggml_backend_t ggml_backend_numa_init(const char * params, void * user_data) {
    static std::mutex init_mutex;
    static ggml_backend_t cached_backend = nullptr;

    std::lock_guard<std::mutex> lock(init_mutex);
    if (cached_backend != nullptr) {
        return cached_backend;
    }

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

    // ggml_backend_t backend = (ggml_backend_t)malloc(sizeof(struct ggml_backend));
    // if (!backend) {
    //     fprintf(stderr, "[NUMA] malloc failed\n");
    //     delete ctx;
    //     return nullptr;
    // }

    // fprintf(stderr, "[NUMA] init success\n");

    // cached_backend = backend;
    // return backend;

    ggml_backend_t backend = (ggml_backend_t)malloc(sizeof(struct ggml_backend));
    if (!backend) {
        fprintf(stderr, "[NUMA] malloc failed\n");
        delete ctx;
        return nullptr;
    }
    backend->iface   = numa_backend_i;
    backend->context = ctx;
    backend->guid = ggml_backend_numa_guid();
    return backend;
}

ggml_backend_buffer_type_t ggml_backend_numa_buffer_type(void) {
    // fprintf(stderr, "[NUMA] buffer_type called, numa_available=%d\n", numa_available());
    if (numa_available() < 0) {
        fprintf(stderr, "[NUMA] numa_available < 0, returning nullptr\n");
        return nullptr;
    }

    // 从环境变量获取目标 node
    int target_node = 0;
    if (const char* p = getenv("GGML_NUMA_NODE")) {
        target_node = atoi(p);
    }

    // 设置 buft->context 为目标 node
    // numa_buft.context = (void *)(intptr_t)target_node;
    // fprintf(stderr, "[NUMA] Using target node %d\n", target_node);

    // fprintf(stderr, "[NUMA] returning &numa_buft\n");
    // return &numa_buft;
    return get_numa_buft(target_node);
}

} // extern "C"