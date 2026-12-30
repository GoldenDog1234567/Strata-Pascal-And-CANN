#include "device.hpp"
#include "strata/kernels/gdn_pairing.hpp"

using namespace AscendC;
using namespace strata_cann;

// Reduce adjacent pairs. The last repeat may hold only part of a vector.
__aicore__ inline void pairs(const LocalTensor<float>& dst, const LocalTensor<float>& src, uint32_t n) {
    // vcpadd counts the destination stride in 128-byte half vectors.
    if (n >= 64) PairReduceSum(dst, src, n / 64, 64, 1, 1, 8);
    const uint32_t full = n / 64 * 64;
    if (full < n) PairReduceSum(dst[full / 2], src[full], 1, n - full, 1, 1, 8);
}

extern "C" __global__ __aicore__ void strata_gdn_conv(GM_ADDR history, GM_ADDR data, GM_ADDR weights,
                                                     GM_ADDR dst, uint32_t channels) {
    TPipe pipe;
    TQue<TPosition::VECIN, 1> input;
    TQue<TPosition::VECOUT, 1> output;
    TBuf<TPosition::VECCALC> indices, scratch;
    constexpr uint32_t tile_c = conv_tile;
    pipe.InitBuffer(input, 1, 8 * tile_c * sizeof(float));
    pipe.InitBuffer(output, 1, 4 * tile_c * sizeof(float));
    pipe.InitBuffer(indices, 7 * tile_c * sizeof(uint32_t));
    pipe.InitBuffer(scratch, 6 * tile_c * sizeof(float));
    auto state = buffer(history, 3 * channels);
    auto x = buffer(data, channels);
    auto w = buffer(weights, 4 * channels);
    auto y = buffer(dst, channels);

    // Two byte-offset maps over [history(C,3) | x(C)]. Build only once per core.
    auto taps = indices.Get<uint32_t>();
    auto slide = taps[4 * tile_c];
    for (uint32_t c = 0; c < tile_c && c < channels; ++c) {
        for (uint32_t i = 0; i < 3; ++i) taps.SetValue(4 * c + i, (3 * c + i) * 4);
        taps.SetValue(4 * c + 3, (3 * tile_c + c) * 4);
        slide.SetValue(3 * c, (3 * c + 1) * 4);
        slide.SetValue(3 * c + 1, (3 * c + 2) * 4);
        slide.SetValue(3 * c + 2, (3 * tile_c + c) * 4);
    }
    fence<HardEvent::S_V>();
    for (uint32_t c = GetBlockIdx() * tile_c; c < channels; c += GetBlockNum() * tile_c) {
        const uint32_t n = channels - c < tile_c ? channels - c : tile_c;
        auto src = input.AllocTensor<float>();
        DataCopy(src, state[3 * c], 3 * n);
        DataCopy(src[3 * tile_c], x[c], n);
        DataCopy(src[4 * tile_c], w[4 * c], 4 * n);
        input.EnQue(src);
        auto in = input.DeQue<float>();
        auto out = output.AllocTensor<float>();
        auto p = scratch.Get<float>();
        Gather(p, in, taps, 0, 4 * n);
        Gather(out, in, slide, 0, 3 * n);
        Mul(p, p, in[4 * tile_c], 4 * n);
        pairs(p[4 * tile_c], p, 4 * n);
        pairs(out[3 * tile_c], p[4 * tile_c], 2 * n);
        output.EnQue(out);
        input.FreeTensor(in);
        auto result = output.DeQue<float>();
        DataCopy(state[3 * c], result, 3 * n);
        DataCopy(y[c], result[3 * tile_c], n);
        output.FreeTensor(result);
    }
}

// Each broadcast block holds eight copies of one key/query coefficient. One
// repeat handles up to 64 columns of a row. A zero source repeat stride reuses
// the same delta vector in every row of the outer product.
__aicore__ inline void scale_rows(const LocalTensor<float>& dst, const LocalTensor<float>& src,
                                  const LocalTensor<float>& coeff, uint32_t s, bool outer) {
    const auto stride = static_cast<uint8_t>(s / 8);
    const BinaryRepeatParams params{1, 1, 0, stride, static_cast<uint8_t>(outer ? 0 : stride), 1};
    for (uint32_t j = 0; j < s; j += 64)
        Mul(dst[j], src[j], coeff, s - j < 64 ? s - j : 64, s, params);
}

__aicore__ inline void sum_rows(const LocalTensor<float>& dst, const LocalTensor<float>& tmp, uint32_t s) {
    // Leave the middle row in place when the active count is odd.
    for (uint32_t n = s; n > 2; n = (n + 1) / 2)
        Add(tmp, tmp, tmp[((n + 1) / 2) * s], (n / 2) * s);
    Add(dst, tmp, tmp[s], s);
}

// A core owns an entire head. Strided DMA packs state[i, h, :] as a contiguous
// S x S matrix in UB, so both passes use the same snapshot and write it once.
extern "C" __global__ __aicore__ void strata_gdn_step(GM_ADDR history, GM_ADDR query, GM_ADDR key, GM_ADDR value,
                                                     GM_ADDR gates, GM_ADDR betas, GM_ADDR dst,
                                                     uint32_t s, uint32_t hk, uint32_t hv) {
    TPipe pipe;
    TQue<TPosition::VECIN, 1> input;
    TQue<TPosition::VECOUT, 1> output;
    TBuf<TPosition::VECCALC> scratch;
    const uint32_t size = s * s;
    pipe.InitBuffer(input, 1, (size + 3 * s + 16) * sizeof(float));
    pipe.InitBuffer(output, 1, (size + s) * sizeof(float));
    pipe.InitBuffer(scratch, 9 * s * sizeof(float));
    auto state = buffer(history, hv * size);
    auto q = buffer(query, hk * s);
    auto k = buffer(key, hk * s);
    auto v = buffer(value, hv * s);
    auto gate = buffer(gates, hv);
    auto beta = buffer(betas, hv);
    auto y = buffer(dst, hv * s);
    const auto gap = static_cast<uint16_t>((hv - 1) * s / 8);
    const auto rows = static_cast<uint16_t>(s);
    const auto blocks = static_cast<uint16_t>(s / 8);
    for (uint32_t h = GetBlockIdx(); h < hv; h += GetBlockNum()) {
        const uint32_t head = STRATA_GDN_QH(h, hk, hv);
        auto src = input.AllocTensor<float>();
        DataCopy(src, state[h * s], DataCopyParams{rows, blocks, gap, 0});
        DataCopy(src[size], q[head * s], s);
        DataCopy(src[size + s], k[head * s], s);
        DataCopy(src[size + 2 * s], v[h * s], s);
        DataCopy(src[size + 3 * s], gate[h / 8 * 8], 8);
        DataCopy(src[size + 3 * s + 8], beta[h / 8 * 8], 8);
        input.EnQue(src);

        auto in = input.DeQue<float>();
        auto out = output.AllocTensor<float>();
        auto readout = out[size];
        auto delta = scratch.Get<float>();
        auto coeff = delta[s];
        auto decay = in[size + 3 * s];
        Exp(decay, decay, 8);
        fence<HardEvent::V_S>();
        Muls(out, in, decay.GetValue(h % 8), size);
        // Reuse the old state's UB storage after applying the decay.
        Brcb(coeff, in[size + s], s / 8, {1, 8});
        scale_rows(in, out, coeff, s, false);
        sum_rows(delta, in, s);
        Sub(delta, in[size + 2 * s], delta, s);
        Muls(delta, delta, decay.GetValue(8 + h % 8), s);
        scale_rows(in, delta, coeff, s, true);
        Add(out, out, in, size);
        Brcb(coeff, in[size], s / 8, {1, 8});
        scale_rows(in, out, coeff, s, false);
        sum_rows(readout, in, s);
        output.EnQue(out);
        input.FreeTensor(in);
        auto result = output.DeQue<float>();
        DataCopy(state[h * s], result, DataCopyParams{rows, blocks, 0, gap});
        DataCopy(y[h * s], result[size], s);
        output.FreeTensor(result);
    }
}
