// Research CPU implementation of the RTL bit format, with a row address table.
#include "rqc.h"
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <vector>

struct Record {
  uint64_t raw_bytes, rows, row_bytes, generation;
  std::vector<uint32_t> offsets;
  std::vector<uint8_t> payload;
};
static uint64_t generation = 0;
static std::unordered_map<ggml_tensor *, std::unique_ptr<Record>> owned;
static uint64_t stored_bytes = 0;
static std::atomic<uint64_t> decoded_rows{0};
static const int compressed_flag = 1 << 20;
// Each compute thread holds at most one decoded row. Upgrade for wider models.
alignas(64) static thread_local uint8_t scratch[65536];
static void read_exact(FILE *f, void *dst, size_t n) {
  if (fread(dst, 1, n, f) != n)
    throw std::runtime_error("Truncated RQC tensor");
}
extern "C" int ggml_rqc_load(ggml_tensor *t, FILE *f) {
  try {
    uint64_t h[4];
    read_exact(f, h, sizeof(h));
    auto r = std::make_unique<Record>();
    r->raw_bytes = h[0];
    r->rows = h[2];
    r->row_bytes = h[3];
    r->generation = ++generation;
    if (h[0] != ggml_nbytes(t) || h[1] > h[0] + (h[2] + 1) * 8)
      throw std::runtime_error("RQC size mismatch");
    if (h[2]) {
      if (t->type != GGML_TYPE_Q8_0 || h[3] != t->nb[1] ||
          h[2] * h[3] != h[0] || h[3] > sizeof(scratch))
        throw std::runtime_error("Unsupported RQC shape");
      r->offsets.resize(h[2] + 1);
      read_exact(f, r->offsets.data(), r->offsets.size() * 4);
      if (r->offsets.front() != 0 || r->offsets.back() != h[1])
        throw std::runtime_error("Bad RQC row index");
      for (size_t i = 0; i < h[2]; ++i)
        if (r->offsets[i] >= r->offsets[i + 1])
          throw std::runtime_error("Unordered RQC rows");
    } else if (h[0] != h[1])
      throw std::runtime_error("Raw size mismatch");
    r->payload.resize(h[1]);
    read_exact(f, r->payload.data(), h[1]);
    stored_bytes +=
        r->payload.capacity() + r->offsets.capacity() * 4 + sizeof(Record);
    t->data = r->payload.data();
    if (h[2]) {
      t->extra = r.get();
      t->flags |= compressed_flag;
    }
    owned.emplace(t, std::move(r));
    return 0;
  } catch (const std::exception &e) {
    fprintf(stderr, "RQC load: %s\n", e.what());
    return -1;
  }
}
extern "C" void ggml_rqc_free(ggml_tensor *t) {
  auto it = owned.find(t);
  if (it != owned.end()) {
    owned.erase(it);
    t->data = nullptr;
    t->extra = nullptr;
    t->flags &= ~compressed_flag;
  }
}
extern "C" bool ggml_rqc_is(const ggml_tensor *t) {
  return (t->flags & compressed_flag) != 0;
}
struct Reader {
  const uint8_t *p;
  const uint8_t *end;
  uint64_t acc = 0;
  int held = 0;
  uint32_t get(int n) {
    while (held < n) {
      GGML_ASSERT(p < end);
      acc |= uint64_t(*p++) << held;
      held += 8;
    }
    uint32_t v = uint32_t(acc) & ((1u << n) - 1);
    acc >>= n;
    held -= n;
    return v;
  }
};
static const void *decode_row(const ggml_tensor *t, size_t row) {
  if (!ggml_rqc_is(t))
    return (const uint8_t *)t->data + row * t->nb[1];
  const auto &r = *(const Record *)t->extra;
  GGML_ASSERT(row < r.rows);
  const uint8_t *p = r.payload.data() + r.offsets[row],
                *end = r.payload.data() + r.offsets[row + 1];
  GGML_ASSERT(p < end);
  uint8_t kind = *p++;
  if (kind == 0) {
    GGML_ASSERT(size_t(end - p) == r.row_bytes);
    return p;
  }
  GGML_ASSERT(kind == 1);
  Reader bits{p, end};
  for (size_t off = 0; off < r.row_bytes; off += 34) {
    uint32_t mode = bits.get(2), scale = bits.get(16);
    scratch[off] = scale & 255;
    scratch[off + 1] = scale >> 8;
    for (int j = 0; j < 32; ++j) {
      uint32_t v;
      if (mode == 0)
        v = bits.get(8);
      else {
        int k = mode + 3;
        uint32_t q = 0;
        while (!bits.get(1)) {
          ++q;
          GGML_ASSERT(q <= 15);
        }
        uint32_t u = (q << k) | bits.get(k);
        GGML_ASSERT(u <= 255);
        int s = (u & 1) ? -int(u / 2) - 1 : int(u / 2);
        v = uint8_t(s);
      }
      scratch[off + 2 + j] = uint8_t(v);
    }
  }
  decoded_rows.fetch_add(1, std::memory_order_relaxed);
  return scratch;
}
extern "C" const void *ggml_rqc_row(const ggml_tensor *t, size_t row) {
  if (!ggml_rqc_is(t))
    return (const uint8_t *)t->data + row * t->nb[1];
  const auto &r = *(const Record *)t->extra;
  // Keep one small row tile for prompt tokens that reuse the same weights.
  alignas(64) static thread_local uint8_t cache[131072];
  static thread_local uint64_t cached_generation = 0;
  static thread_local size_t first = 0, count = 0;
  static const bool enabled = getenv("RQC_DISABLE_CACHE") == nullptr;
  if (!enabled)
    return decode_row(t, row);
  if (cached_generation == r.generation && row >= first && row < first + count)
    return cache + (row - first) * r.row_bytes;
  const size_t tile = std::min(size_t(16), sizeof(cache) / r.row_bytes);
  GGML_ASSERT(tile > 0);
  first = row / tile * tile;
  count = std::min(tile, size_t(r.rows - first));
  cached_generation = r.generation;
  for (size_t i = 0; i < count; ++i)
    memcpy(cache + i * r.row_bytes, decode_row(t, first + i), r.row_bytes);
  return cache + (row - first) * r.row_bytes;
}
extern "C" uint64_t ggml_rqc_bytes(void) { return stored_bytes; }
extern "C" uint64_t ggml_rqc_rows_decoded(void) { return decoded_rows.load(); }
