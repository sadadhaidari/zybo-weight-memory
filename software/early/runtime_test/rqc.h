#pragma once
#include <ggml.h>
#include <stdio.h>
#ifdef __cplusplus
extern "C" {
#endif
GGML_API int ggml_rqc_load(struct ggml_tensor *t, FILE *f);
GGML_API void ggml_rqc_free(struct ggml_tensor *t);
GGML_API bool ggml_rqc_is(const struct ggml_tensor *t);
GGML_API const void *ggml_rqc_row(const struct ggml_tensor *t, size_t row);
GGML_API uint64_t ggml_rqc_bytes(void);
GGML_API uint64_t ggml_rqc_rows_decoded(void);
#ifdef __cplusplus
}
#endif
