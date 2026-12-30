#include "device.hpp"

using namespace AscendC;
using namespace strata_cann;

// A group can contain fewer than 32 bytes of codes (e.g. 16 S2 codes).
// Read whole packed words and individual metadata values, never padded rows.
extern "C" __global__ __aicore__ void strata_embedding(GM_ADDR codes, GM_ADDR scales, GM_ADDR offsets,
                                                      GM_ADDR dst, uint32_t groups, uint32_t width,
                                                      uint32_t bits, int32_t bias, uint32_t use_offset) {
    TPipe pipe;
    TQue<TPosition::VECOUT, 1> output;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(output, 1, width * sizeof(float));
    pipe.InitBuffer(scratch, width * sizeof(int32_t));
    const uint32_t per_word = 32 / bits;
    const uint32_t mask = (1u << bits) - 1;
    const uint32_t words = width / per_word;
    auto packed = buffer<uint32_t>(codes, groups * words);
    auto scale = buffer(scales, groups);
    auto offset = buffer(offsets, groups);
    auto y = buffer(dst, groups * width);
    auto codes_i32 = scratch.Get<int32_t>();
    for (uint32_t g = GetBlockIdx(); g < groups; g += GetBlockNum()) {
        for (uint32_t j = 0; j < words; ++j) {
            uint32_t word = packed.GetValue(g * words + j);
            for (uint32_t k = 0; k < per_word; ++k) {
                codes_i32.SetValue(j * per_word + k, static_cast<int32_t>(word & mask) + bias);
                word >>= bits;
            }
        }
        fence<HardEvent::S_V>();
        auto out = output.AllocTensor<float>();
        Cast(out, codes_i32, RoundMode::CAST_NONE, width);
        fence<HardEvent::V_S>();
        Muls(out, out, scale.GetValue(g), width);
        Adds(out, out, use_offset ? offset.GetValue(g) : 0.0f, width);
        output.EnQue(out);
        auto result = output.DeQue<float>();
        DataCopy(y[g * width], result, width);
        output.FreeTensor(result);
    }
}

extern "C" __global__ __aicore__ void strata_moe_combine(GM_ADDR parts, GM_ADDR weights, GM_ADDR shared,
                                                        GM_ADDR dst, uint32_t width, uint32_t k, uint32_t has_shared) {
    TPipe pipe;
    TQue<TPosition::VECIN, 1> input;
    TQue<TPosition::VECOUT, 1> output;
    constexpr uint32_t chunk = combine_tile;
    pipe.InitBuffer(input, 1, chunk * sizeof(float));
    pipe.InitBuffer(output, 1, chunk * sizeof(float));
    auto x = buffer(parts, width * k);
    auto w = buffer(weights, k);
    auto residual = buffer(shared, width);
    auto y = buffer(dst, width);
    for (uint64_t off = GetBlockIdx() * chunk; off < width; off += GetBlockNum() * chunk) {
        const uint32_t n = width - off < chunk ? width - off : chunk;
        auto out = output.AllocTensor<float>();
        Duplicate(out, 0.0f, n);
        for (uint32_t e = 0; e < k + has_shared; ++e) {
            auto src = input.AllocTensor<float>();
            if (e < k) DataCopy(src, x[e * width + off], n);
            else DataCopy(src, residual[off], n);
            input.EnQue(src);
            auto part = input.DeQue<float>();
            if (e < k) Muls(part, part, w.GetValue(e), n);
            Add(out, out, part, n);
            input.FreeTensor(part);
        }
        output.EnQue(out);
        auto result = output.DeQue<float>();
        DataCopy(y[off], result, n);
        output.FreeTensor(result);
    }
}

extern "C" __global__ __aicore__ void strata_rope(GM_ADDR data, GM_ADDR dst, GM_ADDR cosines, GM_ADDR sines,
                                                 GM_ADDR positions, uint32_t rows, uint32_t width, uint32_t pairs) {
    TPipe pipe;
    TQue<TPosition::VECIN, 1> input;
    TQue<TPosition::VECOUT, 1> output;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(input, 1, (width + 2 * pairs) * sizeof(float));
    pipe.InitBuffer(output, 1, width * sizeof(float));
    pipe.InitBuffer(scratch, pairs * sizeof(float));
    auto x = buffer(data, rows * width);
    auto y = buffer(dst, rows * width);
    auto pos = buffer<int32_t>(positions, rows);
    // The caller owns the table bounds. The index stays on device across tokens.
    GlobalTensor<float> cos_tab, sin_tab;
    cos_tab.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cosines));
    sin_tab.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sines));
    auto tmp = scratch.Get<float>();
    for (uint32_t r = GetBlockIdx(); r < rows; r += GetBlockNum()) {
        const int32_t position = pos.GetValue(r);
        if (position < 0) continue;
        const uint64_t p = uint64_t(position) * pairs;
        auto src = input.AllocTensor<float>();
        DataCopy(src, x[r * width], width);
        DataCopy(src[width], cos_tab[p], pairs);
        DataCopy(src[width + pairs], sin_tab[p], pairs);
        input.EnQue(src);
        auto in = input.DeQue<float>();
        auto out = output.AllocTensor<float>();
        rotate(out, in, in[width], in[width + pairs], tmp, width, pairs);
        output.EnQue(out);
        input.FreeTensor(in);
        auto result = output.DeQue<float>();
        DataCopy(y[r * width], result, width);
        output.FreeTensor(result);
    }
}
