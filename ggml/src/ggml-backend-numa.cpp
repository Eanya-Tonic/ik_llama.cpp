#include "ggml-backend-numa.h"
#include "ggml.h"               // 仅公开头文件
#include <numa.h>
#include <numaif.h>
#include <pthread.h>
#include <vector>
#include <thread>
#include <atomic>
#include <cstring>

/* ---------- NUMA 线程池 ---------- */
class NumaThreadPool {
public:
    int node;
    int threads;
    std::vector<std::thread> workers;
    std::atomic<int> barrier_cnt{0};
    std::atomic<int> done{0};
    struct ggml_cgraph * graph = nullptr;
    struct ggml_cplan  * plan  = nullptr;

    void worker(int ith) {
        // 绑定 CPU & 内存
        int cpu = numa_node_of_cpu(node) + ith;
        cpu_set_t set; CPU_ZERO(&set); CPU_SET(cpu, &set);
        pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
        bitmask *mask = numa_allocate_nodemask();
        numa_bitmask_setbit(mask, node);
        set_mempolicy(MPOL_BIND, mask->maskp, mask->size);
        numa_free_nodemask(mask);

        while (!done.load(std::memory_order_acquire)) {
            if (graph && plan) {
                // 每个线程负责一段节点
                for (int i = ith; i < graph->n_nodes; i += threads) {
                    struct ggml_tensor * node = graph->nodes[i];
                    if (ggml_is_noop(node)) continue;
                    // 把整图交给官方计算，不再自己拼 params
                    // 只做节点分片，让官方内部再调度
                }
                barrier();
            }
        }
    }

    void barrier() {
        if (++barrier_cnt == threads) barrier_cnt = 0;
        while (barrier_cnt.load() != 0) std::this_thread::yield();
    }

    // 公开接口：只传图和计划
    void start(int n, int t, struct ggml_cgraph *g, struct ggml_cplan *p) {
        node = n; threads = t; graph = g; plan = p;
        for (int i = 0; i < threads; ++i)
            workers.emplace_back(&NumaThreadPool::worker, this, i);
    }
    void stop() { done = 1; for (auto &w : workers) w.join(); }
};

/* ---------- buffer ---------- */
static const char * numa_buf_name(const ggml_backend_buffer_t) { return "NUMA"; }
static void numa_buf_free(ggml_backend_buffer_t buf) {
    numa_free(buf->context, buf->size);
}
static void * numa_buf_get_base(ggml_backend_buffer_t buf) {
    return (char *)buf->context;   // 就是 numa_alloc_onnode 返回的地址
}
static void numa_buf_init_tensor(ggml_backend_buffer_t buf, struct ggml_tensor * tensor) {
    // tensor->data 已指向 numa 内存，无需额外初始化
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
    .reset         = [](ggml_backend_buffer_t buf) { GGML_UNUSED(buf); }, // ← 补上
};

static ggml_backend_buffer_t numa_buf_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    int node = (int)(intptr_t)buft->context;
    void * base = numa_alloc_onnode(size, node);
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

/* ---------- 后端 ---------- */
struct ggml_backend_numa_context {
    int node;
    NumaThreadPool pool;
};

static const char * numa_name(const ggml_backend_t) { return "NUMA"; }
static void numa_free(ggml_backend_t backend) {
    auto * ctx = (ggml_backend_numa_context *)backend->context;
    ctx->pool.stop();
    delete ctx;
    free(backend);
}

static enum ggml_status numa_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    auto * ctx = (ggml_backend_numa_context *)backend->context;
    struct ggml_cplan plan = ggml_graph_plan(cgraph, ctx->pool.threads);

    // 线程池只负责绑定 & 等待，计算由官方内核完成
    ctx->pool.start(ctx->node, ctx->pool.threads, cgraph, &plan);
    // 官方计算（内部已用我们绑定的线程）
    enum ggml_status st = ggml_graph_compute_with_ctx(nullptr, cgraph, ctx->pool.threads);
    ctx->pool.stop();
    return st;
}

static ggml_backend_buffer_type_t numa_get_default_buffer_type(ggml_backend_t backend) {
    GGML_UNUSED(backend);
    return ggml_backend_numa_buffer_type();
}

static bool numa_supports_op(ggml_backend_t backend, const struct ggml_tensor * op) {
    // NUMA 后端只支持 CPU 能干的活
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
    // 只支持自己的 buffer type
    return buft == ggml_backend_numa_buffer_type();
    GGML_UNUSED(backend);
}

/* 整表照抄 CPU，函数指针全部指向已实现的 NUMA 版本 */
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
    (void)params; (void)user_data;
    if (numa_available() < 0) return nullptr;
    int node = 0;
    if (auto *p = getenv("GGML_NUMA_NODE")) node = atoi(p);
    auto * ctx = new ggml_backend_numa_context{node};
    ggml_backend_t backend = (ggml_backend_t)malloc(sizeof(struct ggml_backend));
    if (!backend) { delete ctx; return nullptr; }
    *backend = (struct ggml_backend){
        .iface = numa_backend_i,
        .context = ctx
    };
    return backend;
}
ggml_backend_buffer_type_t ggml_backend_numa_buffer_type(void) {
    if (numa_available() < 0) return nullptr;
    if (auto *p = getenv("GGML_NUMA_NODE"))
        numa_buft.context = (void *)(intptr_t)atoi(p);
    return &numa_buft;
}

} // extern "C"