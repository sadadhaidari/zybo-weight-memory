// Expose the project loader and row access functions to ggml.
// Source: project C interface; ggml_tensor is defined in the upstream header.
// Upstream header:
// https://github.com/ggml-org/llama.cpp/tree/391fac16460f15233a7740550d858ac96df3419d/ggml/include/ggml.h
// Upstream license: LICENSE-llama.cpp.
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
