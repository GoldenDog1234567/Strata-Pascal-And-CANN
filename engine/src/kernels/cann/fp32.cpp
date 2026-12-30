#include "convert.hpp"

using namespace AscendC;
using namespace strata_cann;

extern "C" __global__ __aicore__ void strata_qsa_gate(GM_ADDR attn, GM_ADDR query, GM_ADDR dst,
                                                     uint32_t heads, uint32_t dim, uint32_t fp16) {
    TPipe pipe;
    TQue<TPosition::VECIN, 1> input;
    TQue<TPosition::VECOUT, 1> output;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(input, 1, 2 * dim * sizeof(float));
    pipe.InitBuffer(output, 1, dim * sizeof(float));
    pipe.InitBuffer(scratch, 4 * dim * sizeof(float));
    auto x = buffer(attn, heads * dim);
    auto q = buffer(query, 2 * heads * dim);
    auto tmp = scratch.Get<float>();
    for (uint32_t h = GetBlockIdx(); h < heads; h += GetBlockNum()) {
        auto src = input.AllocTensor<float>();
        DataCopy(src, x[h * dim], dim);
        DataCopy(src[dim], q[(2 * h + 1) * dim], dim);
        input.EnQue(src);
        auto in = input.DeQue<float>();
        auto out = output.AllocTensor<float>();
        sigmoid(tmp, in[dim], tmp[dim], dim);
        if (fp16) {
            Mul(tmp, tmp, in, dim);
            convert(out.ReinterpretCast<uint16_t>(), tmp, tmp[dim].ReinterpretCast<int32_t>(), dim, false);
        } else Mul(out, tmp, in, dim);
        input.FreeTensor(in);
        output.EnQue(out);
        auto result = output.DeQue<float>();
        if (fp16) DataCopy(buffer<uint16_t>(dst, heads * dim)[h * dim], result.ReinterpretCast<uint16_t>(), dim);
        else DataCopy(buffer(dst, heads * dim)[h * dim], result, dim);
        output.FreeTensor(result);
    }
}

// softplus(x) = max(x, 0) + log1p(exp(-abs(x))). Recover the bits lost in 1+t
// for negative logits: log1p(t) ~= log(u) + (t - (u - 1)) / u, u = fl(1+t).
__aicore__ inline void softplus(const LocalTensor<float>& dst, const LocalTensor<float>& x,
                                const LocalTensor<float>& t, const LocalTensor<float>& u, uint32_t count) {
    Abs(t, x, count);
    Muls(t, t, -1.0f, count);
    Exp(t, t, count);
    Adds(u, t, 1.0f, count);
    Adds(dst, u, -1.0f, count);
    Sub(t, t, dst, count);
    Div(t, t, u, count);
    Ln(u, u, count);
    Add(t, t, u, count);
    Maxs(dst, x, 0.0f, count);
    Add(dst, dst, t, count);
}

extern "C" __global__ __aicore__ void strata_fp32(GM_ADDR data, GM_ADDR aux, GM_ADDR extra, GM_ADDR dst,
                                                 uint32_t kind, uint32_t n, uint32_t width, float factor, float eps) {
    TPipe pipe;
    TQue<TPosition::VECIN, 1> input;
    TQue<TPosition::VECOUT, 1> output;
    TBuf<TPosition::VECCALC> scratch, sum;
    const bool third = kind == decay_gate || kind == out_norm;
    const bool second = kind == add || kind == weighted_rms || kind == stream_rms || third;
    const bool broadcast = kind == weighted_rms || kind == decay_gate;
    auto x = buffer(data, n);
    auto other = buffer(aux, broadcast ? width : n);
    auto weights = buffer(extra, width);
    auto y = buffer(dst, n);
    pipe.InitBuffer(input, 1, (1 + second + third) * width * sizeof(float));
    pipe.InitBuffer(output, 1, width * sizeof(float));
    if (kind != scale && kind != add && kind != silu) {
        pipe.InitBuffer(scratch, (third ? 2 : 1) * width * sizeof(float));
        pipe.InitBuffer(sum, 32);
    }

    // Disjoint tiles: no other core can reload a value already modified in place.
    for (uint64_t offset = GetBlockIdx() * width; offset < n; offset += GetBlockNum() * width) {
        const uint32_t count = n - offset < width ? n - offset : width;
        auto src = input.AllocTensor<float>();
        DataCopy(src, x[offset], count);
        if (second) DataCopy(src[width], other[broadcast ? 0 : offset], count);
        if (third) DataCopy(src[2 * width], weights, count);
        input.EnQue(src);

        auto in = input.DeQue<float>();
        auto out = output.AllocTensor<float>();
        if (kind == scale) {
            Muls(out, in, factor, count);
        } else if (kind == silu) {
            Silu(out, in, count);
        } else if (kind == add) {
            Add(out, in, in[width], count);
        } else if (kind == beta_gate) {
            sigmoid(out, in, scratch.Get<float>(), count);
        } else if (kind == decay_gate) {
            auto tmp = scratch.Get<float>();
            Add(in, in, in[width], count);
            softplus(out, in, tmp, tmp[width], count);
            Mul(out, out, in[2 * width], count);
        } else {
            auto tmp = scratch.Get<float>();
            normalize(out, in, tmp, sum.Get<float>(), count, factor, eps);
            if (kind == weighted_rms || kind == stream_rms) Mul(out, out, in[width], count);
            if (kind == out_norm) {
                Mul(out, out, in[2 * width], count);
                sigmoid(tmp, in[width], tmp[width], count);
                Mul(out, out, tmp, count);
            }
        }
        output.EnQue(out);
        input.FreeTensor(in);
        auto result = output.DeQue<float>();
        DataCopy(y[offset], result, count);
        output.FreeTensor(result);
    }
}

// One owner per column tile across all streams. On read, replace the up
// projection with the gated FP32 streams, keeping the running sum in UB.
extern "C" __global__ __aicore__ void strata_gr(GM_ADDR data, GM_ADDR other, GM_ADDR inject, GM_ADDR dst,
                                               uint32_t width, uint32_t hc, float inv, uint32_t write) {
    TPipe pipe;
    TQue<TPosition::VECIN, 1> input;
    TQue<TPosition::VECOUT, 1> output;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(input, 1, 2 * tile * sizeof(float));
    pipe.InitBuffer(output, 1, tile * sizeof(float));
    pipe.InitBuffer(scratch, (2 * tile + 16) * sizeof(float));
    auto x = buffer(data, width * hc);
    auto aux = buffer(other, write ? width : width * hc);
    auto y = buffer(dst, write ? width * hc : width);
    auto sum = scratch.Get<float>();
    auto tmp = sum[tile];
    auto gates = tmp[tile];
    if (write) {
        for (uint32_t c = 0; c < hc; ++c) gates.SetValue(c, buffer(inject, hc).GetValue(c));
        fence<HardEvent::S_V>();
        Muls(gates, gates, inv, hc);
        sigmoid(gates, gates, gates[8], hc);
        Muls(gates, gates, 2.f, hc);
        fence<HardEvent::V_S>();
    }
    for (uint32_t d = GetBlockIdx() * tile; d < width; d += GetBlockNum() * tile) {
        const uint32_t n = width - d < tile ? width - d : tile;
        if (!write) Duplicate(sum, 0.f, n);
        for (uint32_t c = 0; c < hc; ++c) {
            const uint32_t off = c * width + d;
            auto src = input.AllocTensor<float>();
            DataCopy(src, x[off], n);
            DataCopy(src[tile], aux[write ? d : off], n);
            input.EnQue(src);
            auto in = input.DeQue<float>();
            auto out = output.AllocTensor<float>();
            if (write) {
                Muls(out, in[tile], gates.GetValue(c), n);
                Add(out, out, in, n);
            } else {
                sigmoid(out, in[tile], tmp, n);
                Mul(out, out, in, n);
                Add(sum, sum, out, n);
            }
            input.FreeTensor(in);
            output.EnQue(out);
            auto row = output.DeQue<float>();
            if (write) DataCopy(y[off], row, n);
            else DataCopy(aux[off], row, n);
            output.FreeTensor(row);
        }
        if (!write) {
            auto out = output.AllocTensor<float>();
            Muls(out, sum, inv, n);
            output.EnQue(out);
            auto row = output.DeQue<float>();
            DataCopy(y[d], row, n);
            output.FreeTensor(row);
        }
    }
}
