#pragma once
#include <stdint.h>
// CANN's host build settings may hide symbols by default. Export the ctypes ABI.
#pragma GCC visibility push(default)
#ifdef __cplusplus
extern "C" {
#endif

enum cvf_mode { CVF_CUBE, CVF_VECTOR, CVF_BODY, CVF_TAIL, CVF_SERIAL, CVF_PARALLEL };
int cvf_device_info(int device, uint32_t* aic, uint32_t* aiv);
void* cvf_create(int device, uint32_t m, uint32_t n, uint32_t k, uint32_t tail_rows,
                 uint32_t vector_blocks, const void* host_a_fp16, const void* host_b_fp16);
int cvf_poison(void* ctx);
int cvf_run(void* ctx, int mode, int repeats, float* elapsed_us);
int cvf_copy(void* ctx, void* host_c_fp32);
void cvf_destroy(void* ctx);
const char* cvf_error(void);
const char* cvf_timing_method(void);

#ifdef __cplusplus
}
#endif
#pragma GCC visibility pop
