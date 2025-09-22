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
#include <functional>
#include <sys/mman.h>
#include <sys/shm.h>
#include <fcntl.h>
#include <unistd.h>

#define GGML_OBJECT_SIZE (16 * 1024)

// 新增的缓冲区结构
struct numa_buffer {
    void* mapped_base;          // 映射的虚拟基地址
    size_t total_size;          // 总大小
    std::vector<void*> node_allocs; // 各节点分配指针（用于释放）
    std::vector<size_t> node_sizes; // 各节点分配大小
    std::atomic<size_t> current_offset{0}; // 当前分配偏移量
    std::mutex alloc_mutex;     // 分配锁
};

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
// 修改后的缓冲区释放函数
static void numa_buf_free(ggml_backend_buffer_t buf) {
    auto* nbuf = (struct numa_buffer*)buf->context;
    if (nbuf) {
        // 释放整个映射区域
        munmap(nbuf->mapped_base, nbuf->total_size);
        
        // 释放NUMA分配的内存
        for (size_t i = 0; i < nbuf->node_allocs.size(); i++) {
            if (nbuf->node_allocs[i]) {
                numa_free(nbuf->node_allocs[i], nbuf->node_sizes[i]);
            }
        }
        
        delete nbuf;
    }
}

// 修改后的获取基地址函数
static void * numa_buf_get_base(ggml_backend_buffer_t buf) {
    if (!buf || !buf->context) {
        return nullptr;
    }
    
    auto* nbuf = (struct numa_buffer*)buf->context;
    return nbuf->mapped_base;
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
    fprintf(stderr, "[NUMA] Allocating %zu bytes\n", size);
    
    // 创建NUMA缓冲区
    auto* nbuf = new numa_buffer();
    
    // 统一计算带安全填充的大小
    const size_t alignment = sysconf(_SC_PAGESIZE);
    const size_t aligned_size = ((size + alignment - 1) / alignment) * alignment;
    const size_t safety_padding = 2 * 1024 * 1024; // 2MB安全填充
    const size_t total_size = aligned_size + safety_padding;
    nbuf->total_size = total_size;
    
    // 获取NUMA节点数
    int num_nodes = numa_max_node() + 1;
    fprintf(stderr, "[NUMA] System has %d NUMA nodes\n", num_nodes);
    
    // 分配连续的虚拟地址空间
    nbuf->mapped_base = mmap(NULL, total_size, PROT_READ | PROT_WRITE, 
                             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (nbuf->mapped_base == MAP_FAILED) {
        fprintf(stderr, "[NUMA] Failed to allocate virtual address space\n");
        delete nbuf;
        return nullptr;
    }
    
    fprintf(stderr, "[NUMA] Virtual address space allocated at %p, size=%zu\n", 
            nbuf->mapped_base, total_size);
    
    // 计算每个节点的块大小
    size_t base_chunk_size = total_size / num_nodes;
    base_chunk_size = ((base_chunk_size + alignment - 1) / alignment) * alignment;
    
    size_t remaining_size = total_size;
    size_t current_offset = 0;
    
    // 保存原始内存策略（按你的原代码）
    struct bitmask* orig_mask = numa_get_membind();
    
    for (int node_id = 0; node_id < num_nodes && remaining_size > 0; node_id++) {
        size_t node_chunk;
        
        if (node_id == num_nodes - 1) {
            node_chunk = remaining_size;
        } else {
            node_chunk = base_chunk_size;
            node_chunk = std::min(node_chunk, remaining_size);
        }
        
        if (node_chunk == 0) continue;
        
        // --- 为每个 block 准备 nodemask ---
        struct bitmask* nodemask = numa_allocate_nodemask();
        numa_bitmask_setbit(nodemask, node_id);

        // 先尝试在目标节点分配一个临时 phys_mem（可用于初始化内容）
        // 注意：即使 phys_mem 分配在正确节点，我们也不直接把它 mmap 到映射上（那很复杂）；
        // 我们使用 mbind + 写入触发映射在目标节点分配页面。
        void* phys_mem = numa_alloc_onnode(node_chunk, node_id);
        if (!phys_mem) {
            fprintf(stderr, "[NUMA] Failed to numa_alloc_onnode %zu on node %d\n", node_chunk, node_id);
            numa_free_nodemask(nodemask);
            continue;
        }

        // 检查 phys_mem 的实际节点（用于调试）
        int actual_node = -1;
        if (get_mempolicy(&actual_node, NULL, 0, phys_mem, MPOL_F_NODE | MPOL_F_ADDR) == 0) {
            if (actual_node != node_id) {
                fprintf(stderr, "[NUMA] WARNING: numa_alloc_onnode returned node %d (requested %d)\n", actual_node, node_id);
                // 继续也许有意义，我们后面会确保映射页分配到 node_id（通过 mbind + 写入）
            }
        }
        
        // 在我们提前创建的虚拟区上选择映射地址
        void* mapping_addr = (char*)nbuf->mapped_base + current_offset;
        
        // 使用 mmap 创建映射（覆盖该范围）
        void* result = mmap(mapping_addr, node_chunk, PROT_READ | PROT_WRITE,
                            MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
        if (result == MAP_FAILED) {
            perror("[NUMA] mmap failed");
            numa_free(phys_mem, node_chunk);
            numa_free_nodemask(nodemask);
            continue;
        }

        // 关键修正：**先对该映射区域设置 mbind（绑定策略），
        // 然后再写入数据以触发 page-fault，使页面在目标 node 分配。**
        if (mbind(mapping_addr, node_chunk, MPOL_BIND, nodemask->maskp, nodemask->size, 0) == -1) {
            perror("[NUMA] mbind (bind) failed");
            // 不立即中止：有些系统允许策略设置失败，但写入可能仍按进程策略分配
        }

        // 现在触发页面在目标 node 分配：使用 memcpy 从 phys_mem（若有）或按页写入
        // 使用页步进以避免一次性触发过大 swap 等问题
        size_t page = sysconf(_SC_PAGESIZE);
        if (phys_mem) {
            // 推荐分块拷贝（避免一次性大拷贝导致不可控行为）
            size_t copied = 0;
            const size_t chunk_step = 4 * 1024 * 1024; // 4MB per loop (可调整)
            while (copied < node_chunk) {
                size_t this_copy = std::min(chunk_step, node_chunk - copied);
                memcpy((char*)mapping_addr + copied, (char*)phys_mem + copied, this_copy);
                copied += this_copy;
            }
        } else {
            // 没有 phys_mem 时，直接逐页写零以触发分配
            volatile char* p = (volatile char*)mapping_addr;
            for (size_t off = 0; off < node_chunk; off += page) {
                p[off] = 0;
            }
        }

        // 可选：强验证刚才分配的页面所在节点（调试用）
        int mapped_node = -1;
        if (get_mempolicy(&mapped_node, NULL, 0, mapping_addr, MPOL_F_NODE | MPOL_F_ADDR) == 0) {
            fprintf(stderr, "[NUMA] After bind+touch: block for node %d at %p reported on node %d\n",
                    node_id, mapping_addr, mapped_node);
        } else {
            // get_mempolicy 失败也无碍（只是调试信息）
        }

        fprintf(stderr, "[NUMA] Allocated block %zu bytes intended for node %d at %p (mapping)\n",
                node_chunk, node_id, mapping_addr);

        // 释放临时 phys_mem（我们已把内容复制到映射上）
        numa_free(phys_mem, node_chunk);
        numa_free_nodemask(nodemask);

        nbuf->node_allocs.push_back(mapping_addr);
        nbuf->node_sizes.push_back(node_chunk);
        
        current_offset += node_chunk;
        remaining_size -= node_chunk;
    }
    
    // 恢复原始内存策略
    numa_set_membind(orig_mask);
    numa_free_nodemask(orig_mask);
    
    fprintf(stderr, "[NUMA] Buffer allocation completed\n");
    
    // 验证最终内存分布
    for (int i = 0; i < num_nodes; i++) {
        if (i < (int)nbuf->node_allocs.size()) {
            void* addr = nbuf->node_allocs[i];
            int node;
            if (get_mempolicy(&node, NULL, 0, addr, MPOL_F_NODE | MPOL_F_ADDR) == 0) {
                fprintf(stderr, "[NUMA] Verification: Block %d at %p is on node %d\n", i, addr, node);
            }
        }
    }
    
    return ggml_backend_buffer_init(buft, numa_buffer_i, nbuf, total_size);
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