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
    const bool second = kind == add || kind == weighted_rms || third;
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
            if (kind == weighted_rms) Mul(out, out, in[width], count);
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
