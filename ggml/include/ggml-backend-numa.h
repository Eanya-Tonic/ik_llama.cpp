#ifndef GGML_BACKEND_NUMA_H
#define GGML_BACKEND_NUMA_H

#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

// ========== 只声明，不定义 ==========
ggml_backend_t ggml_backend_numa_init(const char * params, void * user_data);
ggml_backend_buffer_type_t ggml_backend_numa_buffer_type(void);

#ifdef __cplusplus
}
#endif

#endif