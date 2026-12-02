#include "rqc.h"
#include <cstdio>
#include <cstring>
#include <vector>
static FILE *frame(uint8_t base, int kind = 2, int length = 50,
                   bool escapes = false) {
  FILE *f = tmpfile();
  GGML_ASSERT(f);
  uint64_t h[4] = {64, (uint64_t)length, 1, 64};
  uint32_t offsets[2] = {0, (uint32_t)length};
  fwrite(h, 8, 4, f);
  fwrite(offsets, 4, 2, f);
  std::vector<uint8_t> data(length, 0);
  data[0] = kind;
  data[1] = base;
  for (int i = 34; i < length; ++i)
    data[i] = escapes ? 255 : 238;
  fwrite(data.data(), 1, data.size(), f);
  rewind(f);
  return f;
}
int main() {
  ggml_init_params p{1024 * 1024, nullptr, true};
  auto *ctx = ggml_init(p);
  GGML_ASSERT(ctx);
  auto *t = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, 32, 1);
  FILE *f = frame(241);
  GGML_ASSERT(ggml_rqc_load(t, f) == 0);
  fclose(f);
  auto *original = t->data;
  f = frame(0);
  GGML_ASSERT(ggml_rqc_load(t, f) != 0 && t->data == original);
  fclose(f);
  const auto *v = (const uint16_t *)ggml_rqc_row(t, 0);
  for (int i = 0; i < 32; ++i)
    GGML_ASSERT(v[i] == 0x7f80);
  ggml_rqc_free(t);
  for (int test = 0; test < 4; ++test) {
    f = frame(test == 0 ? 242 : 0, test == 1 ? 3 : 2, test == 2 ? 49 : 50,
              test == 3);
    GGML_ASSERT(ggml_rqc_load(t, f) != 0 && !t->data && !ggml_rqc_is(t));
    fclose(f);
  }
  GGML_ASSERT(ggml_rqc_bytes() == 0);
  ggml_free(ctx);
  puts(
      "PASS native base241 duplicate base242 kind truncation escapes rollback");
}
