// Restore packed BF16 rows just before CPU math needs them.
// Source: project archive format and decoder; integrates with the ggml tensor API.
// ggml API and upstream MIT license:
// https://github.com/ggml-org/llama.cpp/tree/391fac16460f15233a7740550d858ac96df3419d/ggml/include/ggml.h
// AVX2 API reference: https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html
// Upstream license: LICENSE-llama.cpp.
// Exact BF16 exponent-window storage; fixed-width SIMD decode on the common path.
#include "rqc.h"
#include <vector>
#include <unordered_map>
#include <memory>
#include <atomic>
#include <cstring>
#include <stdexcept>
#include <algorithm>
#include <cstdlib>
#include <immintrin.h>
struct Record {
    uint64_t raw_bytes, rows, row_bytes, generation;
    std::vector<uint32_t> offsets;
    std::vector<uint8_t> payload;
};
static std::unordered_map<ggml_tensor *, std::unique_ptr<Record>> owned;
static uint64_t generation = 0, stored_bytes = 0;
static std::atomic<uint64_t> decoded_rows{0};
static const int compressed_flag = 1 << 20;
alignas(64) static thread_local uint16_t scratch[32768];
static void read_exact(FILE *f, void *p, size_t n) {
    if (fread(p, 1, n, f) != n)
        throw std::runtime_error("Truncated exponent archive");
}
// Check frame sizes and escape counts at load time before SIMD reads them.
static void validate_rows(const Record &r) {
    for (size_t row = 0; row < r.rows; ++row) {
        const uint8_t *p = r.payload.data() + r.offsets[row],
                      *end = r.payload.data() + r.offsets[row + 1];
        const uint8_t kind = *p++;
        if (kind == 0) {
            if (size_t(end - p) != r.row_bytes)
                throw std::runtime_error("Bad raw row");
            continue;
        }
        if (kind != 2 || p == end || *p++ > 241)
            throw std::runtime_error("Bad packed row or exponent base");
        for (size_t off = 0; off < r.row_bytes; off += 64) {
            if (end - p < 48)
                throw std::runtime_error("Truncated packed block");
            size_t escapes = 0;
            for (size_t j = 32; j < 48; ++j)
                escapes += ((p[j] & 15) == 15) + ((p[j] >> 4) == 15);
            if (size_t(end - p) < 48 + escapes)
                throw std::runtime_error("Truncated exponent escapes");
            p += 48 + escapes;
        }
        if (p != end)
            throw std::runtime_error("Extra row bytes");
    }
}
extern "C" int ggml_rqc_load(ggml_tensor *t, FILE *f) {
    try {
        if (owned.count(t))
            throw std::runtime_error("Duplicate tensor");
        uint64_t h[4];
        read_exact(f, h, sizeof(h));
        auto r = std::make_unique<Record>();
        r->raw_bytes = h[0];
        r->rows = h[2];
        r->row_bytes = h[3];
        r->generation = ++generation;
        if (h[0] != ggml_nbytes(t) || h[1] > h[0] + (h[2] + 1) * 8)
            throw std::runtime_error("Tensor size mismatch");
        // Validate the row index before it becomes an address into the packed store.
        if (h[2]) {
            if (t->type != GGML_TYPE_BF16 || !h[3] || h[3] != t->nb[1] || h[0] / h[3] != h[2] ||
                h[0] % h[3] || h[3] > sizeof(scratch) || h[3] % 64)
                throw std::runtime_error("Unsupported BF16 shape");
            r->offsets.resize(h[2] + 1);
            read_exact(f, r->offsets.data(), r->offsets.size() * 4);
            if (r->offsets.front() != 0 || r->offsets.back() != h[1])
                throw std::runtime_error("Bad row index");
            for (size_t i = 0; i < h[2]; ++i)
                if (r->offsets[i] >= r->offsets[i + 1])
                    throw std::runtime_error("Unordered rows");
        } else if (h[0] != h[1])
            throw std::runtime_error("Raw size mismatch");
        r->payload.resize(h[1]);
        read_exact(f, r->payload.data(), h[1]);
        validate_rows(*r);
        auto inserted = owned.emplace(t, std::move(r));
        auto &record = *inserted.first->second;
        stored_bytes += record.payload.capacity() + record.offsets.capacity() * 4 + sizeof(Record);
        t->data = record.payload.data();
        if (h[2]) {
            t->extra = &record;
            t->flags |= compressed_flag;
        }
        return 0;
    } catch (const std::exception &e) {
        fprintf(stderr, "BF16 archive: %s\n", e.what());
        return -1;
    }
}
extern "C" void ggml_rqc_free(ggml_tensor *t) {
    auto i = owned.find(t);
    if (i != owned.end()) {
        const auto &r = *i->second;
        stored_bytes -= r.payload.capacity() + r.offsets.capacity() * 4 + sizeof(Record);
        owned.erase(i);
        t->data = nullptr;
        t->extra = nullptr;
        t->flags &= ~compressed_flag;
    }
}
extern "C" bool ggml_rqc_is(const ggml_tensor *t) { return (t->flags & compressed_flag) != 0; }
// Use a per-thread scratch row so CPU workers do not overwrite each other.
static const void *decode_row(const ggml_tensor *t, size_t row) {
    const auto &r = *(const Record *)t->extra;
    GGML_ASSERT(row < r.rows);
    const uint8_t *p = r.payload.data() + r.offsets[row],
                  *end = r.payload.data() + r.offsets[row + 1];
    GGML_ASSERT(p < end);
    uint8_t kind = *p++;
    if (kind == 0) {
        GGML_ASSERT(size_t(end - p) == r.row_bytes);
        memcpy(scratch, p, r.row_bytes);
        return scratch;
    }
    GGML_ASSERT(kind == 2 && p < end);
    const uint8_t base = *p++;
    const __m128i nibble = _mm_set1_epi8(15), base8 = _mm_set1_epi8(base);
    const __m256i frac = _mm256_set1_epi16(127), sign = _mm256_set1_epi16(128);
    for (size_t off = 0; off < r.row_bytes / 2; off += 32) {
        GGML_ASSERT(end - p >= 48);
        __m128i packed = _mm_loadu_si128((const __m128i *)(p + 32));
        __m128i low = _mm_and_si128(packed, nibble),
                high = _mm_and_si128(_mm_srli_epi16(packed, 4), nibble);
        // Code 15 marks the lanes that need a full exponent from the tail.
        uint32_t escapes = uint32_t(_mm_movemask_epi8(_mm_cmpeq_epi8(low, nibble))) |
                           (uint32_t(_mm_movemask_epi8(_mm_cmpeq_epi8(high, nibble))) << 16);
        const uint8_t *next = p + 48;
        if (escapes) {
            alignas(16) uint8_t exp[32];
            _mm_store_si128((__m128i *)exp, low);
            _mm_store_si128((__m128i *)(exp + 16), high);
            while (escapes) {
                unsigned j = __builtin_ctz(escapes);
                GGML_ASSERT(next < end);
                exp[j] = uint8_t(*next++ - base);
                escapes &= escapes - 1;
            }
            low = _mm_load_si128((const __m128i *)exp);
            high = _mm_load_si128((const __m128i *)(exp + 16));
        }
        // Restore the original BF16 fields with integer operations, without rounding.
        __m256i e0 = _mm256_slli_epi16(_mm256_cvtepu8_epi16(_mm_add_epi8(low, base8)), 7);
        __m256i e1 = _mm256_slli_epi16(_mm256_cvtepu8_epi16(_mm_add_epi8(high, base8)), 7);
        __m256i b0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)p));
        __m256i b1 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(p + 16)));
        b0 = _mm256_or_si256(_mm256_and_si256(b0, frac),
                             _mm256_or_si256(e0, _mm256_slli_epi16(_mm256_and_si256(b0, sign), 8)));
        b1 = _mm256_or_si256(_mm256_and_si256(b1, frac),
                             _mm256_or_si256(e1, _mm256_slli_epi16(_mm256_and_si256(b1, sign), 8)));
        _mm256_store_si256((__m256i *)(scratch + off), b0);
        _mm256_store_si256((__m256i *)(scratch + off + 16), b1);
        p = next;
    }
    GGML_ASSERT(p == end);
    return scratch;
}
extern "C" const void *ggml_rqc_row(const ggml_tensor *t, size_t row) {
    if (!ggml_rqc_is(t))
        return (const uint8_t *)t->data + row * t->nb[1];
    const auto &r = *(const Record *)t->extra;
    // Cache a tile of restored rows to avoid repeated decode work on adjacent reads.
    alignas(64) static thread_local uint8_t cache[131072];
    static thread_local uint64_t cached_generation = 0;
    static thread_local size_t first = 0, count = 0;
    static const bool enabled = getenv("RQC_DISABLE_CACHE") == nullptr;
    if (!enabled) {
        decoded_rows.fetch_add(1, std::memory_order_relaxed);
        return decode_row(t, row);
    }
    // The generation tag prevents a stale tile from a freed tensor being reused.
    if (cached_generation == r.generation && row >= first && row < first + count)
        return cache + (row - first) * r.row_bytes;
    const size_t tile = std::min(size_t(16), sizeof(cache) / r.row_bytes);
    GGML_ASSERT(tile);
    first = row / tile * tile;
    count = std::min(tile, size_t(r.rows - first));
    cached_generation = r.generation;
    for (size_t i = 0; i < count; ++i)
        memcpy(cache + i * r.row_bytes, decode_row(t, first + i), r.row_bytes);
    decoded_rows.fetch_add(count, std::memory_order_relaxed);
    return cache + (row - first) * r.row_bytes;
}
extern "C" uint64_t ggml_rqc_bytes(void) { return stored_bytes; }
extern "C" uint64_t ggml_rqc_rows_decoded(void) { return decoded_rows.load(); }
