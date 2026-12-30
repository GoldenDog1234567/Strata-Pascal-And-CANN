#include "convert.hpp"

using namespace AscendC;
using namespace strata_cann;

namespace {
// Rank needs 2*n floats of workspace, ordinary attention needs n.
__aicore__ inline void softmax(const LocalTensor<float>& vals, const LocalTensor<float>& tmp,
                               const LocalTensor<float>& peak, uint32_t n, bool rank = false) {
    ReduceMax(peak, vals, tmp, n);
    fence<HardEvent::V_S>();
    Duplicate(tmp, peak.GetValue(0), n);
    Sub(vals, vals, tmp, n);
    if (rank) {
        // Keep nearby maxima distinct by multiplying by the FP32 reciprocal.
        // For subnormals that multiply can flush to zero on m200: there only,
        // fold the denominator into the exponent before the last rounding.
        Exp(tmp, vals, n);
        ReduceSum(peak, tmp, tmp[n], n);
        fence<HardEvent::V_S>();
        Duplicate(tmp[n], peak.GetValue(0), 8);
        Ln(peak, peak, 1);
        Duplicate(tmp[n + 8], 1.f, 8);
        Div(tmp[n], tmp[n + 8], tmp[n], 8);
        fence<HardEvent::V_S>();
        Muls(tmp, tmp, tmp.GetValue(n), n);
        Duplicate(tmp[n], peak.GetValue(0), n);
        Sub(vals, vals, tmp[n], n);
        Exp(vals, vals, n);
        auto mask = tmp[n].ReinterpretCast<int32_t>();
        Adds(mask, tmp.ReinterpretCast<int32_t>(), -0x00800000, n);
        Maxs(mask, mask, -1, n);
        Mins(mask, mask, 0, n);
        auto lo = vals.ReinterpretCast<uint16_t>(), hi = tmp.ReinterpretCast<uint16_t>();
        auto bits = mask.ReinterpretCast<uint16_t>();
        And(lo, lo, bits, 2 * n);
        Not(bits, bits, 2 * n);
        And(hi, hi, bits, 2 * n);
        Or(lo, lo, hi, 2 * n);
        return;
    }
    Exp(vals, vals, n);
    ReduceSum(peak, vals, tmp, n);
    fence<HardEvent::V_S>();
    Duplicate(tmp, peak.GetValue(0), n);
    Div(vals, vals, tmp, n);
}

__aicore__ inline uint32_t selection_width(GM_ADDR step, uint32_t cap, uint32_t dynamic) {
    if (!dynamic) return cap;
    auto state = buffer<int32_t>(step, 4);
    const uint32_t width = state.GetValue(3);
    return width <= cap ? width : 0;
}
}  // namespace

extern "C" __global__ __aicore__ void strata_router(GM_ADDR logits, GM_ADDR ids, GM_ADDR weights,
                                                   uint32_t tokens, uint32_t experts, uint32_t k) {
    TPipe pipe;
    TQue<TPosition::VECIN, 1> input;
    TQue<TPosition::VECOUT, 1> output;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(input, 1, experts * sizeof(float));
    pipe.InitBuffer(output, 1, 64 * sizeof(float));
    pipe.InitBuffer(scratch, (2 * experts + 16 + 128) * sizeof(float));
    auto x = buffer(logits, tokens * experts);
    auto index = buffer<int32_t>(ids, tokens * k);
    auto prob = buffer(weights, tokens * k);
    auto tmp = scratch.Get<float>();
    auto peak = tmp[2 * experts + 8];
    auto picked = peak[8];
    auto order = picked[64].ReinterpretCast<int32_t>();
    for (uint32_t t = GetBlockIdx(); t < tokens; t += GetBlockNum()) {
        auto src = input.AllocTensor<float>();
        DataCopy(src, x[t * experts], experts);
        input.EnQue(src);
        auto vals = input.DeQue<float>();
        softmax(vals, tmp, peak, experts, true);
        // ReduceMax returns the first maximum. Remove the selected entry
        // with a negative sentinel so even underflowed zeros remain eligible.
        for (uint32_t j = 0; j < k; ++j) {
            ReduceMax(peak, vals, tmp, experts, true);
            fence<HardEvent::V_S>();
            const uint32_t id = peak.ReinterpretCast<uint32_t>().GetValue(1);
            order.SetValue(j, int32_t(id));
            picked.SetValue(j, peak.GetValue(0));
            vals.SetValue(id, -1.0f);
            fence<HardEvent::S_V>();
        }
        input.FreeTensor(vals);
        ReduceSum(peak, picked, tmp, k);
        Maxs(peak, peak, 0x1p-14f, 1);
        fence<HardEvent::V_S>();
        Duplicate(tmp, peak.GetValue(0), k);
        Div(picked, picked, tmp, k);
        store_row(output, index[t * k], order, k);
        store_row(output, prob[t * k], picked, k);
    }
}

// Pool layout: [physical page, KV head, slot, column]. The gathered scratch
// instead interleaves heads within a cell. The page map always stays on device.
extern "C" __global__ __aicore__ void strata_kv(GM_ADDR keys, GM_ADDR values, GM_ADDR pages, GM_ADDR ids,
                                               GM_ADDR step, GM_ADDR kbuf, GM_ADDR vbuf, uint32_t count,
                                               uint32_t heads, uint32_t dim, uint32_t page_size,
                                               uint32_t append, uint32_t dynamic, uint32_t step_stride,
                                               uint32_t cur_stride, uint32_t pool_stride) {
    TPipe pipe;
    TQue<TPosition::VECIN, 1> input;
    TQue<TPosition::VECOUT, 1> output;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(input, 1, 2 * dim * sizeof(float));
    pipe.InitBuffer(output, 1, 2 * dim * sizeof(uint16_t));
    if (append) pipe.InitBuffer(scratch, 3 * dim * sizeof(int32_t));
    GlobalTensor<uint16_t> kpool, vpool;
    GlobalTensor<int32_t> table;
    kpool.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(keys));
    vpool.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(values));
    table.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pages));
    auto selected = buffer<int32_t>(ids, append ? 1 : count);
    const uint32_t n = append ? (dynamic ? count : 1) : selection_width(step, count, dynamic);
    auto states = buffer<int32_t>(step, dynamic && append ? (n - 1) * step_stride + 1 : 1);
    auto pools = buffer<uint64_t>(keys, n * pool_stride);
    for (uint32_t i = GetBlockIdx(); i < n * heads; i += GetBlockNum()) {
        const uint32_t token = i / heads;
        const int32_t pos = append ? (dynamic ? states.GetValue(token * step_stride) : int32_t(count))
                                   : selected.GetValue(token);
        if (pos < 0) continue;
        if (pool_stride) {
            // Device array of QsaAttnPools. The launcher verifies these pointer offsets.
            const uint32_t base = token * pool_stride;
            kpool.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(pools.GetValue(base)));
            vpool.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(pools.GetValue(base + 1)));
            table.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pools.GetValue(base + 8)));
        }
        const int32_t page = table.GetValue(pos / page_size);
        if (page < 0) continue;  // A non-resident page is never a physical address.
        const uint64_t offset = ((uint64_t(page) * heads + i % heads) * page_size + pos % page_size) * dim;
        auto out = output.AllocTensor<uint16_t>();
        if (append) {
            auto src = input.AllocTensor<float>();
            const uint32_t start = token * cur_stride + (i % heads) * dim;
            const uint32_t extent = (n - 1) * cur_stride + heads * dim;
            DataCopy(src, buffer(kbuf, extent)[start], dim);
            DataCopy(src[dim], buffer(vbuf, extent)[start], dim);
            input.EnQue(src);
            auto in = input.DeQue<float>();
            convert(out, in, scratch.Get<int32_t>(), dim, false);
            convert(out[dim], in[dim], scratch.Get<int32_t>(), dim, false);
            input.FreeTensor(in);
        } else {
            auto src = input.AllocTensor<uint16_t>();
            DataCopy(src, kpool[offset], dim);
            DataCopy(src[dim], vpool[offset], dim);
            input.EnQue(src);
            auto in = input.DeQue<uint16_t>();
            DataCopy(out, in, 2 * dim);
            input.FreeTensor(in);
        }
        output.EnQue(out);
        auto result = output.DeQue<uint16_t>();
        if (append) {
            DataCopy(kpool[offset], result, dim);
            DataCopy(vpool[offset], result[dim], dim);
        } else {
            DataCopy(buffer<uint16_t>(kbuf, count * heads * dim)[i * dim], result, dim);
            DataCopy(buffer<uint16_t>(vbuf, count * heads * dim)[i * dim], result[dim], dim);
        }
        output.FreeTensor(result);
    }
}

// One query head per core, streaming only the selected KV rows, 32 at a time.
extern "C" __global__ __aicore__ void strata_attend(GM_ADDR query, GM_ADDR keys, GM_ADDR values, GM_ADDR step,
                                                   GM_ADDR dst, GM_ADDR weights, uint32_t cap, uint32_t heads,
                                                   uint32_t kv, uint32_t dim, float scale, uint32_t dynamic,
                                                   uint32_t capture) {
    constexpr uint32_t chunk = 32;
    const uint32_t n = selection_width(step, cap, dynamic);
    // No two scalar stores may share a GM cache line on different cores.
    const uint32_t workers = capture && n < 8 ? 1 : GetBlockNum();
    if (GetBlockIdx() >= workers) return;
    const uint32_t pitch = (cap + 31) / 32 * 32;
    const uint32_t work = pitch > chunk * dim ? pitch : chunk * dim;
    TPipe pipe;
    TQue<TPosition::VECIN, 1> input;
    TQue<TPosition::VECOUT, 1> output;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(input, 1, chunk * dim * sizeof(half));
    pipe.InitBuffer(output, 1, (capture && pitch > dim ? pitch : dim) * sizeof(float));
    pipe.InitBuffer(scratch, (dim + pitch + work + 8 * chunk + 8) * sizeof(float));
    auto q = buffer(query, heads * dim);
    auto k = buffer<half>(keys, cap * kv * dim);
    auto v = buffer<half>(values, cap * kv * dim);
    auto y = buffer(dst, heads * dim);
    auto probs = buffer(weights, heads * n);
    auto vec = scratch.Get<float>();
    auto scores = vec[dim];
    auto tmp = scores[pitch];
    auto coeff = tmp[work];
    auto peak = coeff[8 * chunk];
    const uint8_t stride = dim / 8;
    const uint16_t gap = (kv - 1) * dim / 16;
    for (uint32_t h = GetBlockIdx(); h < heads; h += workers) {
        const uint32_t head = h / (heads / kv);
        if (n) {
            auto src = input.AllocTensor<float>();
            DataCopy(src, q[h * dim], dim);
            input.EnQue(src);
            auto in = input.DeQue<float>();
            DataCopy(vec, in, dim);
            input.FreeTensor(in);
            for (uint32_t j = 0; j < n; j += chunk) {
                const uint16_t len = n - j < chunk ? n - j : chunk;
                auto raw = input.AllocTensor<half>();
                DataCopy(raw, k[(j * kv + head) * dim], DataCopyParams{len, uint16_t(dim / 16), gap, 0});
                input.EnQue(raw);
                auto rows = input.DeQue<half>();
                Cast(tmp, rows, RoundMode::CAST_NONE, len * dim);
                input.FreeTensor(rows);
                for (uint32_t d = 0; d < dim; d += 64) {
                    Mul(tmp[d], tmp[d], vec[d], 64, len, {1, 1, 1, stride, stride, 0});
                    if (d) Add(tmp, tmp, tmp[d], 64, len, {1, 1, 1, stride, stride, stride});
                }
                WholeReduceSum(scores[j], tmp, 64, len, 1, 1, stride);
            }
            Muls(scores, scores, scale, n);
            softmax(scores, tmp, peak, n);
            if (capture) store_row(output, probs[h * n], scores, n);
        }
        auto out = output.AllocTensor<float>();
        Duplicate(out, 0.f, dim);
        for (uint32_t j = 0; j < n; j += chunk) {
            const uint16_t len = n - j < chunk ? n - j : chunk;
            auto raw = input.AllocTensor<half>();
            DataCopy(raw, v[(j * kv + head) * dim], DataCopyParams{len, uint16_t(dim / 16), gap, 0});
            input.EnQue(raw);
            auto rows = input.DeQue<half>();
            Cast(tmp, rows, RoundMode::CAST_NONE, len * dim);
            input.FreeTensor(rows);
            Brcb(coeff, scores[j], (len + 7) / 8, {1, 8});
            for (uint32_t d = 0; d < dim; d += 64)
                Mul(tmp[d], tmp[d], coeff, 64, len, {1, 1, 0, stride, stride, 1});
            for (uint32_t m = len; m > 1; m = (m + 1) / 2)
                Add(tmp, tmp, tmp[((m + 1) / 2) * dim], (m / 2) * dim);
            Add(out, out, tmp, dim);
        }
        output.EnQue(out);
        auto result = output.DeQue<float>();
        DataCopy(y[h * dim], result, dim);
        output.FreeTensor(result);
    }
}
