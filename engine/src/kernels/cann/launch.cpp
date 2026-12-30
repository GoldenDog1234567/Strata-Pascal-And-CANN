#include "strata/artifact/dequant.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/dequant_s2.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/gdn.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/kernels/s2_gemv_q8.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/s_gemv.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "fp32.hpp"
#include "s2.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <string>

#ifdef ASCENDC_CPU_DEBUG
#include "tikicpulib.h"
extern "C" void strata_fp32(uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint32_t, uint32_t, uint32_t, float, float);
extern "C" void strata_gr(uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint32_t, uint32_t, float, uint32_t);
extern "C" void strata_gdn_conv(uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint32_t);
extern "C" void strata_gdn_step(uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*,
                                uint32_t, uint32_t, uint32_t);
extern "C" void strata_to_16(uint8_t*, uint8_t*, uint32_t, uint32_t);
extern "C" void strata_quant(uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*,
                             uint32_t, uint32_t, uint32_t);
extern "C" void strata_expert(uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*,
                              uint32_t, uint32_t, uint32_t, uint64_t, uint32_t, uint32_t, uint32_t);
extern "C" void strata_hit_select(uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint32_t, uint32_t);
extern "C" void strata_hit_add(uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint32_t, uint32_t);
extern "C" void strata_shared_scale(uint8_t*, uint8_t*, uint8_t*, uint32_t);
extern "C" void strata_dequant(uint8_t*, uint8_t*, uint32_t, uint32_t);
extern "C" void strata_q8_gemv(uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint32_t, uint32_t,
                               uint32_t, uint32_t, float, float, uint32_t, uint64_t, uint64_t);
extern "C" void strata_bf16_gemv(uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint32_t, uint32_t, uint32_t);
extern "C" void strata_embedding(uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint32_t, uint32_t, uint32_t, int32_t, uint32_t);
extern "C" void strata_moe_combine(uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint32_t, uint32_t, uint32_t);
extern "C" void strata_rope(uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint32_t, uint32_t, uint32_t);
extern "C" void strata_router(uint8_t*, uint8_t*, uint8_t*, uint32_t, uint32_t, uint32_t);
extern "C" void strata_kv(uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*,
                          uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
extern "C" void strata_attend(uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint32_t,
                              uint32_t, uint32_t, uint32_t, float, uint32_t, uint32_t);
extern "C" void strata_qsa_gate(uint8_t*, uint8_t*, uint8_t*, uint32_t, uint32_t, uint32_t);
extern "C" void strata_index_append(uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*,
                                    uint8_t*, uint8_t*, uint32_t, uint32_t, uint32_t, uint32_t, float, float, float);
extern "C" void strata_index(uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint32_t, uint32_t, uint32_t,
                             uint32_t, uint32_t, uint32_t);
extern "C" void strata_topk(uint8_t*, uint8_t*, uint8_t*, uint32_t, uint32_t);
extern "C" void strata_greedy(uint8_t*, uint8_t*, uint32_t, uint32_t);
#else
#include "acl/acl.h"
#include "aclrtlaunch_strata_fp32.h"
#include "aclrtlaunch_strata_gr.h"
#include "aclrtlaunch_strata_gdn_conv.h"
#include "aclrtlaunch_strata_gdn_step.h"
#include "aclrtlaunch_strata_to_16.h"
#include "aclrtlaunch_strata_quant.h"
#include "aclrtlaunch_strata_expert.h"
#include "aclrtlaunch_strata_hit_select.h"
#include "aclrtlaunch_strata_hit_add.h"
#include "aclrtlaunch_strata_shared_scale.h"
#include "aclrtlaunch_strata_dequant.h"
#include "aclrtlaunch_strata_q8_gemv.h"
#include "aclrtlaunch_strata_bf16_gemv.h"
#include "aclrtlaunch_strata_embedding.h"
#include "aclrtlaunch_strata_moe_combine.h"
#include "aclrtlaunch_strata_rope.h"
#include "aclrtlaunch_strata_router.h"
#include "aclrtlaunch_strata_kv.h"
#include "aclrtlaunch_strata_attend.h"
#include "aclrtlaunch_strata_qsa_gate.h"
#include "aclrtlaunch_strata_index_append.h"
#include "aclrtlaunch_strata_index.h"
#include "aclrtlaunch_strata_topk.h"
#include "aclrtlaunch_strata_greedy.h"
#endif

namespace strata::kernels {
namespace {
using namespace strata_cann;
RopeScaling scaling;

uint8_t* gm(const void* p) {
    if (!p) throw std::invalid_argument("CANN: missing device buffer");
    return static_cast<uint8_t*>(const_cast<void*>(p));
}

uint32_t cores(uint32_t n, uint32_t width = 1) {
    return std::min(8u, 1 + (n - 1) / width);
}

#ifdef ASCENDC_CPU_DEBUG
// ICPU_RUN_KF counts its arguments in the preprocessor and allocates before
// reading them. Validate all buffers before entering the macro.
#define CANN_RUN(kernel, blocks, stream, ...) do {         \
    (void)(stream);                                       \
    AscendC::SetKernelMode(KernelMode::AIV_MODE);          \
    ICPU_RUN_KF(kernel, blocks, __VA_ARGS__);              \
} while (0)
#else
void finish(aclError rc, const char* name, void* stream) {
    if (rc != ACL_SUCCESS) throw std::runtime_error(std::string("CANN: ") + name + " launch failed: " + std::to_string(rc));
    if (!stream) {
        const auto sync = aclrtSynchronizeDevice();
        if (sync != ACL_SUCCESS) throw std::runtime_error("CANN: device sync failed: " + std::to_string(sync));
    }
}
#define CANN_RUN(kernel, blocks, stream, ...) \
    finish(ACLRT_LAUNCH_KERNEL(kernel)(blocks, stream, __VA_ARGS__), #kernel, stream)
#endif

// Norms and per-head gates fit one row in UB. Flat vectors may end in a short tile.
void launch(Op op, float* dst, const float* x, const float* other, const float* w,
            int64_t rows, int64_t cols, float factor, float eps, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    const bool rowwise = op == rms || op == weighted_rms || op == stream_rms || op == l2 || op == out_norm || op == decay_gate;
    const auto limit = op == decay_gate || op == out_norm ? tile : max_width;
    if (cols % 8 || (rowwise && cols > limit) || rows > UINT32_MAX / cols)
        throw std::invalid_argument("CANN: invalid FP32 row width or element count");
    const bool third = op == decay_gate || op == out_norm;
    const uint32_t n = static_cast<uint32_t>(rows * cols);
    const uint32_t width = rowwise ? static_cast<uint32_t>(cols) : tile;
    const uint32_t kind = op;
    auto *src = gm(x), *out = gm(dst);
    auto* aux = gm(third || op == add || op == weighted_rms || op == stream_rms ? other : x);
    auto* extra = gm(third ? w : x);
    CANN_RUN(strata_fp32, cores(n, width), stream, src, aux, extra, out, kind, n, width, factor, eps);
}

void to_16(const float* x, uint16_t* y, int64_t n, uint32_t bf16, void* stream) {
    if (n <= 0) return;
    if (n % 16 || n > UINT32_MAX) throw std::invalid_argument("CANN: 16-bit output needs whole 32-byte blocks");
    auto *src = gm(x), *dst = gm(y);
    const uint32_t count = n;
    CANN_RUN(strata_to_16, cores(count, tile), stream, src, dst, count, bf16);
}

void check_q8(int64_t n, bool k) {
    const int block = k ? 256 : 32;
    if (n % block || n / block > UINT32_MAX / (k ? q8k_bytes : q80_bytes))
        throw std::invalid_argument("CANN: incomplete Q8 block or packed byte count overflow");
}

void quantize(const float* x, int64_t n, uint8_t* a, uint8_t* b, uint16_t* c, uint32_t images, void* stream,
              const float* up = nullptr, float* products = nullptr, float* scales = nullptr,
              const int32_t* hits = nullptr, uint32_t per_hit = 0) {
    if (n <= 0 || !images) return;
    if (images == bf) return to_16(x, c, n, 1, stream);
    check_q8(n, images & q8k);
    const uint32_t count = n;
    auto* src = gm(x);
    auto* small = images & q80 ? gm(a) : src;
    auto* large = images & q8k ? gm(b) : src;
    auto* bits = images & bf ? gm(c) : src;
    const bool fused = (images & swilu) && !(images & interleaved);
    auto *other = fused ? gm(up) : src, *dst = fused ? gm(products) : src;
    auto *d = images & scaled ? gm(scales) : src, *active = hits ? gm(hits) : src;
    const uint32_t step = images & (bf | q8k | scaled) ? 256 : 32;
    CANN_RUN(strata_quant, cores(count, step), stream, src, small, large, bits,
             other, dst, d, active, count, images, per_hit);
}

void dequantize(const uint8_t* blocks, float* x, int64_t n, uint32_t k, void* stream) {
    if (n <= 0) return;
    check_q8(n, k);
    const uint32_t count = n;
    auto *src = gm(blocks), *out = gm(x);
    CANN_RUN(strata_dequant, cores(count, k ? 256 : 32), stream, src, out, count, k);
}

void check_matrix(int64_t n_in, int64_t n_out, const SForm& form, const float* offsets, bool k) {
    const int depth = form.code_bits, size = form.group_elems;
    const bool lut = form.codebook == Codebook::Iq4Nl;
    if ((depth != 2 && depth != 4 && depth != 8) || size < 16 || (size & (size - 1)) || n_in % size ||
        n_in > max_width || n_in % (256 / depth) || (k && n_in % 256) || n_out % 8 ||
        n_out > UINT32_MAX / (n_in / (8 / depth)) || form.has_offset != (offsets != nullptr) ||
        (lut ? depth != 4 : form.codebook != Codebook::Affine) || form.code_bias < -255 || form.code_bias > 255)
        throw std::invalid_argument("CANN: invalid quantized matrix geometry, codebook or offset plane");
}

void quantized_gemv(const uint8_t* x, const uint8_t* codes, const float* scales, const float* offsets,
                    float* y, int64_t n_in, int64_t n_out, const SForm& form, bool k, void* stream) {
    if (n_in <= 0 || n_out <= 0) return;
    check_matrix(n_in, n_out, form, offsets, k);
    const bool lut = form.codebook == Codebook::Iq4Nl;
    const uint32_t width = n_in, rows = n_out, bits = form.code_bits, group = form.group_elems;
    const uint32_t mode = (k ? use_k : 0u) | (offsets ? use_offset : 0u) | (lut ? use_lut : 0u);
    const float inv = 1.f / group, bias = float(form.code_bias);
    auto *src = gm(x), *packed = gm(codes), *s = gm(scales), *o = gm(offsets ? offsets : scales), *out = gm(y);
    uint64_t table[2]{};
    if (lut) std::memcpy(table, strata::kvalues_iq4nl, sizeof(table));
    CANN_RUN(strata_q8_gemv, cores(rows, 8), stream, src, packed, s, o, out, width, rows, bits, group, inv,
             bias, mode, table[0], table[1]);
}

void check_qsa(const QsaShapes& s) {
    if (s.n_head_kv <= 0 || s.n_head <= 0 || s.n_head % s.n_head_kv || s.n_head > 1024 ||
        s.head_dim <= 0 || s.head_dim > 256 || s.head_dim % 64)
        throw std::invalid_argument("CANN: invalid grouped attention geometry");
}

static_assert(index_cells == kTopkMaxCells);

void check_index(const QsaShapes& s) {
    if (s.idx_dim <= 0 || s.idx_dim > 256 || s.idx_dim % 8 || s.idx_n_head <= 0 || s.idx_n_head > 32 ||
        s.idx_block < 2 || s.idx_block > 32 || s.idx_top_k <= 0 || s.idx_top_k > INT32_MAX)
        throw std::invalid_argument("CANN: invalid QSA indexer geometry");
}

void index_scores(const float* pooled, const float* q, const float* bias, const QsaShapes& s, const int32_t* step,
                  int64_t blocks, int64_t cells, float* scores, void* stream) {
    check_index(s);
    if (blocks <= 0 || blocks > INT32_MAX || cells < 0 || cells > index_cells || (!step && !cells))
        throw std::invalid_argument("CANN: invalid QSA index capacity or step");
    const uint32_t dim = s.idx_dim, heads = s.idx_n_head, block = s.idx_block, n = cells, cap = blocks;
    const uint32_t has_bias = bias != nullptr;
    auto *keys = gm(pooled), *query = gm(q), *extra = bias ? gm(bias) : keys, *state = step ? gm(step) : keys;
    auto *out = gm(scores);
    CANN_RUN(strata_index, cores(cap, 32), stream, keys, query, extra, state, out, dim, heads, block, n, cap, has_bias);
}

void select_cells(const float* scores, const QsaShapes& s, int64_t cap, const int32_t* step,
                  int64_t cells, int32_t* ids, void* stream) {
    check_index(s);
    if (cells < 0 || cells > index_cells || (!step && !cells) || cap < qsa_selection_width(step ? index_cells : cells, s))
        throw std::invalid_argument("CANN: invalid QSA selection count, capacity or step");
    const uint32_t n = cells, budget = qsa_selection_width(index_cells, s);
    auto *src = gm(scores), *state = step ? gm(step) : src, *out = gm(ids);
    CANN_RUN(strata_topk, 1u, stream, src, state, out, n, budget);
}

void kv_transfer(const uint16_t* keys, const uint16_t* values, const int32_t* pages, const int32_t* ids,
                 const int32_t* step, int64_t count, const void* kbuf, const void* vbuf,
                 const QsaShapes& s, uint32_t append, void* stream, int step_stride = 0, int cur_stride = 0,
                 const QsaAttnPools* pools = nullptr) {
    check_qsa(s);
    if (s.page_size <= 0 || s.page_size > INT32_MAX || count < 0 || count > INT32_MAX ||
        (!append && count > UINT32_MAX / (s.n_head_kv * s.head_dim)))
        throw std::invalid_argument("CANN: invalid KV page size, position or capacity");
    if (!append && !count) return;
    const uint32_t n = count, heads = s.n_head_kv, dim = s.head_dim, page = s.page_size, dynamic = step != nullptr;
    static_assert(sizeof(void*) == 8 && sizeof(QsaAttnPools) % 8 == 0 && offsetof(QsaAttnPools, k_pool) == 0 &&
                  offsetof(QsaAttnPools, v_pool) == 8 && offsetof(QsaAttnPools, page_table) == 64);
    const uint32_t pool_stride = pools ? sizeof(QsaAttnPools) / 8 : 0;
    const uint32_t rows = append && !dynamic ? 1 : n;
    if (append && dynamic && n > 1 &&
        (step_stride < kStepCount || cur_stride < int(heads * dim) ||
         (count - 1) * step_stride + kStepCount > UINT32_MAX ||
         (count - 1) * cur_stride + heads * dim > UINT32_MAX || count * pool_stride > UINT32_MAX))
        throw std::invalid_argument("CANN: invalid batched KV stride or size");
    const uint32_t ss = rows > 1 ? step_stride : 0, cs = rows > 1 ? cur_stride : 0;
    auto *k = pools ? gm(pools) : gm(keys), *v = pools ? k : gm(values), *map = pools ? k : gm(pages);
    auto *sel = append ? map : gm(ids);
    auto *state = dynamic ? gm(step) : map, *a = gm(kbuf), *b = gm(vbuf);
    CANN_RUN(strata_kv, cores(rows * heads), stream, k, v, map, sel, state, a, b,
             n, heads, dim, page, append, dynamic, ss, cs, pool_stride);
}

void attend(const float* q, const uint16_t* k, const uint16_t* v, const int32_t* step, int64_t limit,
            const QsaShapes& s, float* attn, float* weights, void* stream) {
    check_qsa(s);
    if (limit < 0 || limit > max_width) throw std::invalid_argument("CANN: invalid attention selection capacity");
    const uint32_t cap = limit, heads = s.n_head, kv = s.n_head_kv, dim = s.head_dim;
    const float scale = 1.f / std::sqrt(float(dim));
    const uint32_t dynamic = step != nullptr, capture = weights != nullptr;
    auto *out = gm(attn), *query = cap ? gm(q) : out, *keys = cap ? gm(k) : out, *values = cap ? gm(v) : out;
    auto *state = dynamic ? gm(step) : out, *probs = capture ? gm(weights) : out;
    CANN_RUN(strata_attend, cores(heads), stream, query, keys, values, state, out, probs,
             cap, heads, kv, dim, scale, dynamic, capture);
}

void qsa_gate(const float* x, const float* full, const QsaShapes& s, void* dst, uint32_t fp16, void* stream) {
    check_qsa(s);
    const uint32_t heads = s.n_head, dim = s.head_dim;
    auto *src = gm(x), *q = gm(full), *out = gm(dst);
    CANN_RUN(strata_qsa_gate, cores(heads), stream, src, q, out, heads, dim, fp16);
}
}  // namespace

void scale_inplace(float* x, int64_t n, float s, void* stream) {
    launch(scale, x, x, nullptr, nullptr, 1, n, s, 0, stream);
}

void add_inplace(float* dst, const float* src, int64_t n, void* stream) {
    launch(add, dst, dst, src, nullptr, 1, n, 0, 0, stream);
}

void silu_inplace(float* x, int64_t n, void* stream) {
    launch(silu, x, x, nullptr, nullptr, 1, n, 0, 0, stream);
}

void f32_to_f16_bulk(const float* x, uint16_t* y, int64_t n, void* stream) {
    to_16(x, y, n, 0, stream);
}

void f32_to_bf16_bulk(const float* x, uint16_t* y, int64_t n, void* stream) {
    to_16(x, y, n, 1, stream);
}

void quantize_q8_0(const float* x, uint8_t* blocks, int64_t n, void* stream) {
    quantize(x, n, blocks, nullptr, nullptr, q80, stream);
}

void quantize_q8_0_scaled(const float* x, uint8_t* blocks, float* scales, int64_t n, void* stream) {
    quantize(x, n, blocks, nullptr, nullptr, q80 | scaled, stream, nullptr, nullptr, scales);
}

void swilu_quantize_q8_0_scaled(const float* gate, const float* up, float* products, int64_t n, int kind,
                                uint8_t* blocks, float* scales, void* stream) {
    if (kind != 0 && kind != 1) throw std::invalid_argument("CANN: unsupported SwiGLU arithmetic");
    quantize(gate, n, blocks, nullptr, nullptr, q80 | swilu | scaled, stream, up, products, scales);
}

void quantize_q8_K(const float* x, uint8_t* blocks, int64_t n, void* stream) {
    quantize(x, n, nullptr, blocks, nullptr, q8k, stream);
}

void swilu_quantize_q8_0(const float* gate, const float* up, float* products, int64_t n, int kind,
                         uint8_t* blocks, void* stream) {
    if (kind != 0 && kind != 1) throw std::invalid_argument("CANN: unsupported SwiGLU arithmetic");
    quantize(gate, n, blocks, nullptr, nullptr, q80 | swilu, stream, up, products);
}

void swilu_quantize_q8_K(const float* gate, const float* up, float* products, int64_t n, int kind,
                         uint8_t* blocks, void* stream) {
    if (kind != 0 && kind != 1) throw std::invalid_argument("CANN: unsupported SwiGLU arithmetic");
    quantize(gate, n, nullptr, blocks, nullptr, q8k | swilu, stream, up, products);
}

void quantize_act_images(const float* x, int64_t n, uint8_t* a, uint8_t* b, uint16_t* c, void* stream) {
    if (n > 0 && n % 256) throw std::invalid_argument("CANN: activation images require whole 256-element blocks");
    quantize(x, n, a, b, c, (a ? q80 : 0u) | (b ? q8k : 0u) | (c ? bf : 0u), stream);
}

void dequant_q8_0(const uint8_t* blocks, float* x, int64_t n, void* stream) {
    dequantize(blocks, x, n, 0, stream);
}

void dequant_q8_K(const uint8_t* blocks, float* x, int64_t n, void* stream) {
    dequantize(blocks, x, n, 1, stream);
}

void s2_gemv_q8(const uint8_t* x, const uint8_t* codes, const float* scales, float* y,
                int64_t n_in, int64_t n_out, int threads_per_row, void* stream) {
    if (n_in <= 0 || n_out <= 0) return;
    if (threads_per_row <= 0 || (threads_per_row & (threads_per_row - 1)))
        throw std::invalid_argument("CANN: threads_per_row must be a power of two");
    quantized_gemv(x, codes, scales, nullptr, y, n_in, n_out, SForm{}, false, stream);
}

void s_gemv_q8_0_split(const uint8_t* x, const uint8_t* codes, const float* scales, const float* offsets,
                       float* y, int64_t n_in, int64_t n_out, const SForm& form, void* stream) {
    quantized_gemv(x, codes, scales, offsets, y, n_in, n_out, form, false, stream);
}

void s_gemv_q8k(const uint8_t* x, const uint8_t* codes, const float* scales, const float* offsets,
                float* y, int64_t n_in, int64_t n_out, const SForm& form, void* stream) {
    quantized_gemv(x, codes, scales, offsets, y, n_in, n_out, form, true, stream);
}

void s_gemv_q8k_split(const uint8_t* x, const uint8_t* codes, const float* scales, const float* offsets,
                      float* y, int64_t n_in, int64_t n_out, const SForm& form, void* stream) {
    s_gemv_q8k(x, codes, scales, offsets, y, n_in, n_out, form, stream);
}

void bf16_gemv_pair(const uint16_t* x, const uint16_t* w1, float* y1, int64_t n1, const uint16_t* w2,
                    float* y2, int64_t n2, int64_t n_in, void* stream) {
    if (n_in <= 0 || (!n1 && !n2)) return;
    if (n_in % 16 || n_in > 2 * max_width || n1 < 0 || n2 < 0 || (n1 % 8 && (n1 > 8 || n2)) || (n2 % 8 && n2 > 8) ||
        n1 > UINT32_MAX / n_in || n2 > UINT32_MAX / n_in)
        throw std::invalid_argument("CANN: invalid BF16 GEMV shape or unaligned non-final output");
    const uint32_t width = n_in, rows = n1, rows2 = n2;
    auto *src = gm(x), *a = gm(n1 ? w1 : w2), *b = gm(n2 ? w2 : w1);
    auto *out = gm(n1 ? y1 : y2), *out2 = gm(n2 ? y2 : y1);
    CANN_RUN(strata_bf16_gemv, cores(rows + rows2, 8), stream, src, a, out, b, out2, width, rows, rows2);
}

void bf16_gemv(const uint16_t* x, const uint16_t* w, float* y, int64_t n_in, int64_t n_out, void* stream) {
    bf16_gemv_pair(x, w, y, n_out, nullptr, nullptr, 0, n_in, stream);
}

void bf16_gemv_split(const uint16_t* x, const uint16_t* w, float* y, int64_t n_in, int64_t n_out,
                     int threads_per_row, void* stream) {
    if (n_in <= 0 || n_out <= 0) return;
    if (threads_per_row <= 0 || (threads_per_row & (threads_per_row - 1)))
        throw std::invalid_argument("CANN: threads_per_row must be a power of two");
    // The AI Core uses a vector reduction for every row, independent of GPU warp size.
    bf16_gemv(x, w, y, n_in, n_out, stream);
}

void rms_norm_weighted(float* x, const float* w, int64_t rows, int64_t cols, float eps, void* stream) {
    if (cols <= 0) return;
    launch(w ? weighted_rms : rms, x, x, w, nullptr, rows, cols, 1.0f / static_cast<float>(cols), eps, stream);
}

size_t gr_workspace_init(const GrShapes& s, void* base, GrWorkspace& out) {
    // Bound dimensions before multiplying. All five regions are whole DMA blocks.
    if (s.hc < 1 || s.hc > 8 || s.n_embd < 1 || s.n_embd > max_width || s.n_embd % 8 ||
        s.hc * s.n_embd > 2 * max_width || (s.hc * s.n_embd) % 16 ||
        s.hc_lr < 1 || s.hc_lr > 2 * max_width || s.hc_lr % 16 || uintptr_t(base) % 16)
        throw std::invalid_argument("CANN: invalid GR shape or workspace alignment");
    const size_t n = s.hc * s.n_embd, rank = s.hc_lr;
    out = {};
    auto take = [&](size_t bytes) -> void* {
        const size_t off = out.bytes;
        out.bytes += bytes;
        return base ? static_cast<uint8_t*>(base) + off : nullptr;
    };
    out.xn = static_cast<float*>(take(n * sizeof(float)));
    out.xq = static_cast<uint16_t*>(take(n * sizeof(uint16_t)));
    out.lq = static_cast<uint16_t*>(take(rank * sizeof(uint16_t)));
    out.gated = static_cast<float*>(take(n * sizeof(float)));
    out.lo = static_cast<float*>(take(rank * sizeof(float)));
    return out.bytes;
}

void gr_read(const float* r, const float* norm, const uint16_t* down, const uint16_t* up,
             const uint16_t* wi, float eps, const GrShapes& s, const GrWorkspace& ws,
             float* mixed, float* inject, void* stream) {
    GrWorkspace expected;
    if (!ws.xn || ws.bytes < gr_workspace_init(s, ws.xn, expected) || ws.xq != expected.xq ||
        ws.lq != expected.lq || ws.gated != expected.gated || ws.lo != expected.lo ||
        !r || !norm || !down || !up || (wi && !inject) || !std::isfinite(eps) || eps < 0)
        throw std::invalid_argument("CANN: invalid GR inputs or undersized workspace");
    const uint32_t width = s.n_embd, hc = s.hc, n = width * hc, write = 0;
    const float inv = 1.f / hc;
    auto *x = gm(ws.xn), *gate = gm(ws.gated), *dst = gm(mixed);
    launch(stream_rms, ws.xn, r, norm, nullptr, hc, width, 1.f / width, eps, stream);
    f32_to_bf16_bulk(ws.xn, ws.xq, n, stream);
    bf16_gemv_pair(ws.xq, down, ws.lo, s.hc_lr, wi, inject, wi ? hc : 0, n, stream);
    scale_inplace(ws.lo, s.hc_lr, inv, stream);
    silu_inplace(ws.lo, s.hc_lr, stream);
    f32_to_bf16_bulk(ws.lo, ws.lq, s.hc_lr, stream);
    bf16_gemv(ws.lq, up, ws.gated, s.hc_lr, n, stream);
    CANN_RUN(strata_gr, cores(width, tile), stream, x, gate, x, dst, width, hc, inv, write);
}

void gr_write(const float* r, const float* block, const float* inject, const GrShapes& s, float* out, void* stream) {
    gr_workspace_bytes(s);
    const uint32_t width = s.n_embd, hc = s.hc, write = 1;
    const float inv = 1.f / hc;
    auto *x = gm(r), *value = gm(block), *gate = gm(inject), *dst = gm(out);
    CANN_RUN(strata_gr, cores(width, tile), stream, x, value, gate, dst, width, hc, inv, write);
}

void gdn_l2_norm(float* x, int64_t rows, int64_t cols, float eps, void* stream) {
    launch(l2, x, x, nullptr, nullptr, rows, cols, 1.0f, eps, stream);
}

void gdn_beta_gate(float* beta, int64_t heads, void* stream) {
    launch(beta_gate, beta, beta, nullptr, nullptr, 1, heads, 0, 0, stream);
}

void gdn_gate(const float* alpha, const float* dt, const float* a, float* gate,
              int64_t tokens, int64_t heads, void* stream) {
    launch(decay_gate, gate, alpha, dt, a, tokens, heads, 0, 0, stream);
}

void gdn_out_norm(const float* o, const float* z, const float* w, float* y,
                  int64_t heads, int64_t s, float eps, void* stream) {
    if (s <= 0) return;
    launch(out_norm, y, o, z, w, heads, s, 1.0f / static_cast<float>(s), eps, stream);
}

void gdn_conv_step(float* history, const float* x, const float* w, float* y, int64_t channels,
                   int64_t taps, void* stream) {
    if (channels <= 0 || taps <= 0) return;
    if (taps != 4 || channels % 8 || channels > UINT32_MAX / 4)
        throw std::invalid_argument("CANN: GDN convolution requires 4 taps and aligned channels");
    const uint32_t n = channels;
    auto *st = gm(history), *src = gm(x), *weights = gm(w), *out = gm(y);
    CANN_RUN(strata_gdn_conv, cores(n, conv_tile), stream, st, src, weights, out, n);
}

void gdn_step(float* state, const float* q, const float* k, const float* v, const float* gate,
              const float* beta, float* o, const GdnShapes& shape, void* stream) {
    const auto [size, keys, heads] = shape;
    if (size <= 0 || keys <= 0 || heads <= 0) return;
    // The state stride is a 16-bit count of 32-byte DMA blocks.
    if (size > 128 || size % 8 || heads % 8 || heads % keys || heads - 1 > UINT16_MAX / (size / 8))
        throw std::invalid_argument("CANN: invalid GDN head geometry or state stride");
    const uint32_t s = size, hk = keys, hv = heads;
    auto *st = gm(state), *query = gm(q), *key = gm(k), *value = gm(v);
    auto *g = gm(gate), *b = gm(beta), *out = gm(o);
    CANN_RUN(strata_gdn_step, cores(hv), stream, st, query, key, value, g, b, out, s, hk, hv);
}

void embedding_gather(const uint8_t* codes, const float* scales, const float* offsets, int64_t n,
                      int bits, int bias, int group, float* out, void* stream) {
    if (n <= 0) return;
    if ((bits != 2 && bits != 4 && bits != 8) || group <= 0 || group > int(tile) || group % 16 ||
        n > UINT32_MAX || n % group || bias > INT32_MAX - ((1 << bits) - 1))
        throw std::invalid_argument("CANN: invalid packed embedding geometry or bias");
    const uint32_t groups = n / group, width = group, depth = bits, use_offset = offsets != nullptr;
    auto *src = gm(codes), *s = gm(scales), *o = gm(offsets ? offsets : scales), *dst = gm(out);
    CANN_RUN(strata_embedding, cores(groups), stream, src, s, o, dst, groups, width, depth, bias, use_offset);
}

void dequant_s2(const uint8_t* codes, const float* scales, float* out, int64_t blocks) {
    if (blocks <= 0) return;
    if (blocks > UINT32_MAX / 64) throw std::invalid_argument("CANN: S2 element count overflow");
    embedding_gather(codes, scales, nullptr, blocks * 64, 2, -1, 64, out, nullptr);
}

void moe_hit_select(const int32_t* ids, const int32_t* resident, int k, int experts, int32_t* slot,
                    int32_t* dst, int32_t* count, void* stream) {
    if (k < 0 || k > 64 || experts < k) throw std::invalid_argument("CANN: invalid hit list");
    auto *n = gm(count), *x = k ? gm(ids) : n, *table = k ? gm(resident) : n;
    auto *slots = k ? gm(slot) : n, *indices = k ? gm(dst) : n;
    const uint32_t width = k, total = experts;
    CANN_RUN(strata_hit_select, 1u, stream, x, table, slots, indices, n, width, total);
}

uint64_t moe_hit_grouped_scratch_bytes(int64_t cap, int64_t width, int64_t ff) {
    if (cap < 0 || cap > 64 || width <= 0 || width > max_width || width % 128 ||
        ff <= 0 || ff > max_width || ff % 128)
        throw std::invalid_argument("CANN: invalid S2 hit capacity or expert geometry");
    const size_t chunks = cap * ff / 32;
    return cap * 2 * ff * sizeof(float) + ((chunks * q80_bytes + 31) & ~31ull) + chunks * sizeof(float);
}

void CannS2::grouped(const uint8_t* base, const int32_t* slot, const int32_t* dst, const int32_t* count,
                     int64_t capacity, int64_t pitch, const uint8_t* x, void* scratch, float* out, void* stream,
                     const float* scales) const {
    if (!capacity) return;
    const auto size = moe_hit_grouped_scratch_bytes(capacity, width, ff);
    if (pitch < int64_t(bytes()) || pitch > UINT32_MAX || pitch % 2 || uintptr_t(scratch) % 4)
        throw std::invalid_argument("CANN: invalid S2 blob stride or scratch");
    const uint32_t cap = capacity, active = count != nullptr, fp32 = scales != nullptr;
    const uint64_t stride = pitch;
    auto *arena = gm(base), *slots = gm(slot), *indices = gm(dst), *hits = count ? gm(count) : slots;
    auto *input = gm(x), *d = scales ? gm(scales) : input, *result = gm(out), *gu = gm(scratch);
    auto* blocks = gu + cap * 2 * ff * sizeof(float);
    auto* mid = reinterpret_cast<float*>(gu + size) - cap * (ff / 32);
    auto project = [&](uint32_t down, uint32_t width, uint32_t rows, uint8_t* src, uint8_t* mult, uint8_t* y) {
        auto *codes = arena + (down ? down_codes() : cpu::O_GU_CODES);
        auto *weights = arena + (down ? down_scales() : gu_scales());
        CANN_RUN(strata_expert, cores(rows, 8), stream, src, mult, codes, weights, slots, indices, hits, y,
                 width, rows, cap, stride, active, down, fp32);
    };
    project(0, width, 2 * ff, input, d, gu);
    quantize(reinterpret_cast<float*>(gu), cap * ff, blocks, nullptr, nullptr,
             q80 | swilu | interleaved | (fp32 ? scaled : 0u), stream, nullptr, nullptr, mid, count, count ? ff : 0);
    project(1, ff, width, blocks, gm(mid), result);
}

void moe_hit_grouped_s2(const uint8_t* base, const int32_t* slots, const int32_t* dst, int64_t hits,
                        int64_t bytes, const uint8_t* x, void* scratch, float* out, void* stream, const float* scales) {
    cann_s2.grouped(base, slots, dst, nullptr, hits, bytes, x, scratch, out, stream, scales);
}

void moe_hit_grouped_s2_dev(const uint8_t* base, const int32_t* slots, const int32_t* dst, const int32_t* count,
                            int64_t cap, int64_t bytes, const uint8_t* x, void* scratch, float* out,
                            void* stream, const float* scales) {
    if (cap) gm(count);
    cann_s2.grouped(base, slots, dst, count, cap, bytes, x, scratch, out, stream, scales);
}

void moe_hit_add(float* parts, const float* hit_out, const int32_t* dst, const int32_t* count,
                 int64_t cap, int64_t n_embd, void* stream) {
    if (!cap) return;
    if (cap < 0 || cap > 64 || n_embd < 1 || n_embd > max_width || n_embd % 8)
        throw std::invalid_argument("CANN: invalid hit add shape");
    auto *y = gm(parts), *x = gm(hit_out), *indices = gm(dst), *n = gm(count);
    const uint32_t k = cap, width = n_embd;
    CANN_RUN(strata_hit_add, cores(k), stream, y, x, indices, n, k, width);
}

uint64_t shared_expert_scratch_bytes(int64_t n_ff) {
    if (n_ff <= 0) return 0;
    if (n_ff > max_width || n_ff % 32) throw std::invalid_argument("CANN: invalid shared expert width");
    // Both projections remain live until SwiGLU. Only one activation image is needed afterwards.
    const uint64_t image = std::max(n_ff / 32 * q80_bytes, n_ff / 256 * q8k_bytes);
    return 2 * n_ff * sizeof(float) + ((image + 31) & ~31ull);
}

void shared_expert(const uint8_t* x0, const uint8_t* xk, const uint16_t* xbf, const SForm& gate_form,
                   const uint8_t* gate_codes, const float* gate_scales, const float* gate_off,
                   const SForm& up_form, const uint8_t* up_codes, const float* up_scales, const float* up_off,
                   const SForm& down_form, const uint8_t* down_codes, const float* down_scales,
                   const float* down_off, const uint16_t* gate_inp, float* scratch, float* out,
                   int64_t n_embd, int64_t n_ff, int tpr, void* stream, const float*, const NativeSharedWeights* native) {
    if (n_embd <= 0 || n_ff <= 0) return;
    if (tpr <= 0 || (tpr & (tpr - 1)) || (native && (native->gate_data || native->up_data || native->down_data)))
        throw std::invalid_argument("CANN: shared expert needs canonical weights and power-of-two tpr");
    shared_expert_scratch_bytes(n_ff);
    gm(scratch);
    auto *x = gm(xbf), *scalar = gm(gate_inp), *y = gm(out);
    float *gate = scratch, *up = gate + n_ff;
    auto* packed = reinterpret_cast<uint8_t*>(up + n_ff);
    // Check all three forms and input planes before enqueuing any work.
    auto validate = [&](const SForm& f, const uint8_t* codes, const float* scales, const float* off, bool down) {
        if (f.act_kind != 0 && f.act_kind != 1) throw std::invalid_argument("CANN: invalid activation kind");
        check_matrix(down ? n_ff : n_embd, down ? n_embd : n_ff, f, off, f.act_kind);
        gm(codes);
        gm(scales);
        if (!down) gm(f.act_kind ? xk : x0);
    };
    validate(gate_form, gate_codes, gate_scales, gate_off, false);
    validate(up_form, up_codes, up_scales, up_off, false);
    validate(down_form, down_codes, down_scales, down_off, true);
    quantized_gemv(gate_form.act_kind ? xk : x0, gate_codes, gate_scales, gate_off, gate,
                   n_embd, n_ff, gate_form, gate_form.act_kind, stream);
    quantized_gemv(up_form.act_kind ? xk : x0, up_codes, up_scales, up_off, up,
                   n_embd, n_ff, up_form, up_form.act_kind, stream);
    if (down_form.act_kind) swilu_quantize_q8_K(gate, up, gate, n_ff, 0, packed, stream);
    else swilu_quantize_q8_0(gate, up, gate, n_ff, 0, packed, stream);
    quantized_gemv(packed, down_codes, down_scales, down_off, out, n_ff, n_embd, down_form, down_form.act_kind, stream);
    const uint32_t width = n_embd;
    CANN_RUN(strata_shared_scale, 1u, stream, x, scalar, y, width);
}

void moe_combine(const float* parts, const float* weights, const float* shared, float* y,
                 int64_t n_embd, int64_t k, void* stream) {
    if (n_embd <= 0 || k <= 0) return;
    if (k > 64 || n_embd % 8 || n_embd > UINT32_MAX / k)
        throw std::invalid_argument("CANN: MoE requires aligned rows and at most 64 experts");
    const uint32_t width = n_embd, count = k, has_shared = shared != nullptr;
    auto *src = gm(parts), *w = gm(weights), *extra = gm(shared ? shared : parts), *out = gm(y);
    CANN_RUN(strata_moe_combine, cores(width, combine_tile), stream, src, w, extra, out, width, count, has_shared);
}

void router_top10(const float* logits, int tokens, int experts, int k, int* ids, float* weights, void* stream) {
    if (tokens <= 0) return;
    if (experts <= 0 || experts > 2048 || experts % 8 || k < 1 || k > 64 || k > experts ||
        uint32_t(tokens) > UINT32_MAX / uint32_t(experts))
        throw std::invalid_argument("CANN: invalid expert count or top-k");
    const uint32_t n = tokens, width = experts, count = k;
    auto *src = gm(logits), *order = gm(ids), *out = gm(weights);
    CANN_RUN(strata_router, k < 8 ? 1u : cores(n), stream, src, order, out, n, width, count);
}

void sample_tokens(const float* logits, int tokens, int vocab, const int*, int history_len,
                   const SamplerParams& p, int* out, void* stream) {
    if (tokens <= 0) return;
    if (vocab < 1 || uint32_t(tokens) > UINT32_MAX / uint32_t(vocab) || p.logit_bias ||
        (history_len && p.penalty_last_n > 0) || (!p.greedy && !sampler_temperature_greedy(p.temperature)))
        throw std::invalid_argument("CANN: expected greedy sampling without penalties or logit bias");
    auto *x = gm(logits), *y = gm(out);
    const uint32_t rows = tokens, width = vocab;
    CANN_RUN(strata_greedy, 1u, stream, x, y, rows, width);
}

void qsa_step_fill(int32_t* host, int64_t pos, const QsaShapes& s) {
    if (!host) return;
    if (pos < 0 || pos >= INT32_MAX || s.idx_block <= 0 || s.idx_block > INT32_MAX ||
        s.idx_top_k <= 0 || s.idx_top_k > INT32_MAX)
        throw std::invalid_argument("CANN: invalid QSA step");
    host[kStepPos] = pos;
    host[kStepNKv] = pos + 1;
    host[kStepNBid] = (pos + 1) / s.idx_block;
    host[kStepWidth] = qsa_selection_width(pos + 1, s);
}

void indexer_key_append(const float* raw, const int32_t* pos, int32_t pos_base, const float* w, float eps,
                        const QsaIndexerBuffers& b, const QsaShapes& s, const float* cos_tab,
                        const float* sin_tab, void* stream) {
    check_index(s);
    if (pos_base < 0 || s.n_rot <= 0 || s.n_rot > s.idx_dim || s.n_rot % 16 || b.page_table ||
        !(eps > 0) || !std::isfinite(eps))
        throw std::invalid_argument("CANN: invalid indexer rotation, epsilon or non-contiguous index pool");
    auto *src = gm(raw), *position = gm(pos), *weight = gm(w), *tail = gm(b.tail), *dead = gm(b.dead);
    auto *pooled = gm(b.pooled), *record = gm(b.block_pos), *c = gm(cos_tab), *sn = gm(sin_tab);
    const uint32_t base = pos_base, dim = s.idx_dim, block = s.idx_block, pairs = s.n_rot / 2;
    const float inv_block = 1.f / block, inv_dim = 1.f / dim;
    CANN_RUN(strata_index_append, 1u, stream, src, position, weight, tail, dead, pooled, record, c, sn,
             base, dim, block, pairs, inv_block, inv_dim, eps);
}

void qsa_index(const float* pooled, int64_t n_bid, const float* q, const float* bias, const QsaShapes& s,
               int64_t n, float* scores, void* stream) {
    if (s.idx_block <= 0 || n <= 0 || n_bid != n / s.idx_block || n > index_cells)
        throw std::invalid_argument("CANN: inconsistent QSA cell and block counts");
    index_scores(pooled, q, bias, s, nullptr, n_bid + 1, n, scores, stream);
}

void qsa_index_step(const float* pooled, const float* q, const float* bias, const QsaShapes& s,
                    const int32_t* step, int64_t max_blocks, float* scores, void* stream) {
    index_scores(pooled, q, bias, s, step, max_blocks, 0, scores, stream);
}

void topk_512(const float* scores, int64_t n, const QsaShapes& s, int64_t cap, int32_t* ids, void* stream) {
    if (!n) return;
    select_cells(scores, s, cap, nullptr, n, ids, stream);
}

void topk_512_step(const float* scores, const QsaShapes& s, int64_t cap, const int32_t* step,
                   int32_t* ids, void* stream) {
    select_cells(scores, s, cap, step, 0, ids, stream);
}

void kv_append(uint16_t* k, uint16_t* v, const int32_t* pages, int64_t pos, const float* key,
               const float* value, const QsaShapes& s, void* stream) {
    kv_transfer(k, v, pages, nullptr, nullptr, pos, key, value, s, 1, stream);
}

void kv_append_step(uint16_t* k, uint16_t* v, const int32_t* pages, const int32_t* step, const float* key,
                    const float* value, const QsaShapes& s, void* stream, const KvHostPools* host, memory::KvFormat fmt) {
    kv_append_steps(k, v, pages, step, kStepCount, key, value, 0, 1, s, stream, host, fmt);
}

void kv_append_steps(uint16_t* k, uint16_t* v, const int32_t* pages, const int32_t* steps, int step_stride,
                     const float* key, const float* value, int cur_stride, int tokens, const QsaShapes& s,
                     void* stream, const KvHostPools* host, memory::KvFormat fmt) {
    if (tokens <= 0) return;
    if (!steps || (host && host->present()) || fmt != memory::KvFormat::Fp16)
        throw std::invalid_argument("CANN: KV append requires a step and device-only FP16 storage");
    kv_transfer(k, v, pages, nullptr, steps, tokens, key, value, s, 1, stream, step_stride, cur_stride);
}

void kv_append_fp16_indirect(const QsaAttnPools* pools, const int32_t* steps, int step_stride, const float* key,
                             const float* value, int cur_stride, int tokens, const QsaShapes& s, void* stream) {
    if (tokens <= 0) return;
    if (!steps || !pools) throw std::invalid_argument("CANN: missing indirect KV pools or steps");
    kv_transfer(nullptr, nullptr, nullptr, nullptr, steps, tokens, key, value, s, 1, stream,
                step_stride, cur_stride, pools);
}

void kv_gather(const uint16_t* k, const uint16_t* v, const int32_t* pages, const int32_t* ids, int64_t n,
               const QsaShapes& s, uint16_t* keys, uint16_t* values, void* stream) {
    kv_transfer(k, v, pages, ids, nullptr, n, keys, values, s, 0, stream);
}

void kv_gather_step(const uint16_t* k, const uint16_t* v, const int32_t* pages, const int32_t* ids,
                    const int32_t* step, int64_t cap, const QsaShapes& s, uint16_t* keys, uint16_t* values, void* stream) {
    if (!step) throw std::invalid_argument("CANN: missing KV step");
    kv_transfer(k, v, pages, ids, step, cap, keys, values, s, 0, stream);
}

void qsa_attend(const float* q, const uint16_t* k, const uint16_t* v, int64_t n, const QsaShapes& s,
                float* attn, float* weights, void* stream) {
    attend(q, k, v, nullptr, n, s, attn, weights, stream);
}

void qsa_attend_step(const float* q, const uint16_t* k, const uint16_t* v, const int32_t* step, int64_t cap,
                     const QsaShapes& s, float* attn, float* weights, void* stream) {
    if (!step) throw std::invalid_argument("CANN: missing attention step");
    attend(q, k, v, step, cap, s, attn, weights, stream);
}

void qsa_gate_apply(const float* x, const float* full, const QsaShapes& s, uint16_t* out, void* stream) {
    qsa_gate(x, full, s, out, 1, stream);
}

void qsa_gate_apply_f32(const float* x, const float* full, const QsaShapes& s, float* out, void* stream) {
    qsa_gate(x, full, s, out, 0, stream);
}

void rope_scaling_set(const RopeScaling& sc) { scaling = sc; }
const RopeScaling& rope_scaling() { return scaling; }

void build_rope_table(int n_rot, double theta, int max_pos, float* cos_tab, float* sin_tab) {
    RopeScaling sc;
    sc.freq_base = theta;
    build_rope_table(n_rot, sc, max_pos, cos_tab, sin_tab);
}

void build_rope_table(int n_rot, const RopeScaling& sc, int max_pos, float* cos_tab, float* sin_tab) {
    if (max_pos <= 0 || n_rot <= 0) return;
    if (n_rot % 2 || !cos_tab || !sin_tab) throw std::invalid_argument("CANN: invalid RoPE table");
    if (const char* why = rope_scaling_invalid(sc)) throw std::invalid_argument(why);
    const bool scaled = sc.type != RopeScalingType::None;
    const double magnitude = scaled ? sc.mscale() : 1.0;
    double cd[2]{};
    if (scaled && sc.ext_factor) sc.corr_dims(n_rot, cd);
    for (int i = 0; i < n_rot / 2; ++i) {
        const double freq = std::pow(sc.freq_base, -2.0 * i / n_rot);
        const double mix = scaled && sc.ext_factor ? rope_yarn_ramp(float(cd[0]), float(cd[1]), i) * sc.ext_factor : 0;
        for (int p = 0; p < max_pos; ++p) {
            const double raw = p * freq;
            const double angle = raw * sc.freq_scale() * (1 - mix) + raw * mix;
            const size_t index = size_t(p) * (n_rot / 2) + i;
            cos_tab[index] = float(std::cos(angle) * magnitude);
            sin_tab[index] = float(std::sin(angle) * magnitude);
        }
    }
}

void rope_neox_apply(const float* x, float* out, int64_t rows, int dim, int rot, const float* cos_tab,
                     const float* sin_tab, const int* pos, void* stream) {
    if (rows <= 0 || rot <= 0) return;
    if (dim < rot || dim > int(tile) || dim % 8 || rot % 16 || rows > UINT32_MAX / dim)
        throw std::invalid_argument("CANN: invalid RoPE width or pair count");
    const uint32_t n = rows, width = dim, pairs = rot / 2;
    auto *src = gm(x), *dst = gm(out), *c = gm(cos_tab), *s = gm(sin_tab), *p = gm(pos);
    CANN_RUN(strata_rope, cores(n), stream, src, dst, c, s, p, n, width, pairs);
}
}  // namespace strata::kernels
