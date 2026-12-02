// Verify every native-decoded byte, including tensors unused by text inference.
#include "gguf.h"
#include "rqc.h"
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <vector>
static void read_exact(FILE *f, void *p, size_t n) {
  GGML_ASSERT(fread(p, 1, n, f) == n);
}
int main(int argc, char **argv) {
  GGML_ASSERT(argc == 3);
  ggml_context *ctx = nullptr;
  gguf_init_params p{true, &ctx};
  auto *meta = gguf_init_from_file(argv[1], p);
  GGML_ASSERT(meta && ctx);
  FILE *raw = fopen(argv[1], "rb"), *arc = fopen(argv[2], "rb");
  GGML_ASSERT(raw && arc);
  char magic[8];
  read_exact(arc, magic, 8);
  GGML_ASSERT(!memcmp(magic, "RQROW001", 8));
  uint32_t count;
  read_exact(arc, &count, 4);
  uint64_t bytes = 0, rows = 0;
  GGML_ASSERT(count == gguf_get_n_tensors(meta));
  std::set<std::string> seen;
  std::vector<uint8_t> expected(65536);
  for (uint32_t i = 0; i < count; ++i) {
    uint32_t len;
    read_exact(arc, &len, 4);
    GGML_ASSERT(len <= 1024);
    std::string name(len, '\0');
    read_exact(arc, name.data(), len);
    GGML_ASSERT(seen.insert(name).second);
    auto *t = ggml_get_tensor(ctx, name.c_str());
    GGML_ASSERT(t && !ggml_rqc_load(t, arc));
    auto id = gguf_find_tensor(meta, name.c_str());
    GGML_ASSERT(id >= 0);
    GGML_ASSERT(!_fseeki64(
        raw, gguf_get_data_offset(meta) + gguf_get_tensor_offset(meta, id),
        SEEK_SET));
    if (ggml_rqc_is(t)) {
      for (int64_t row = 0; row < ggml_nrows(t); ++row) {
        read_exact(raw, expected.data(), t->nb[1]);
        GGML_ASSERT(!memcmp(expected.data(), ggml_rqc_row(t, row), t->nb[1]));
        bytes += t->nb[1];
        ++rows;
      }
    } else {
      for (size_t off = 0; off < ggml_nbytes(t); off += expected.size()) {
        size_t n = std::min(expected.size(), ggml_nbytes(t) - off);
        read_exact(raw, expected.data(), n);
        GGML_ASSERT(!memcmp(expected.data(), (uint8_t *)t->data + off, n));
        bytes += n;
      }
    }
    ggml_rqc_free(t);
  }
  GGML_ASSERT(fgetc(arc) == EOF);
  fclose(raw);
  fclose(arc);
  gguf_free(meta);
  ggml_free(ctx);
  printf("{\"pass\":true,\"tensors\":%u,\"restored_bytes\":%llu,\"checked_"
         "rows\":%llu}\n",
         count, (unsigned long long)bytes, (unsigned long long)rows);
}
