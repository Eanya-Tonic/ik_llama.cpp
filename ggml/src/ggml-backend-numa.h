#pragma once
#include "ggml-backend-impl.h"

#ifdef __cplusplus
extern "C" {
#endif

ggml_backend_t ggml_backend_numa_init(const char * params, void * user_data);
ggml_backend_buffer_type_t ggml_backend_numa_buffer_type(void);

#ifdef __cplusplus
}
#endif