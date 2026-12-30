#include "convert.hpp"

using namespace AscendC;
using namespace strata_cann;

extern "C" __global__ __aicore__ void strata_to_16(GM_ADDR data, GM_ADDR dst, uint32_t n, uint32_t bf16) {
    TPipe pipe;
    TQue<TPosition::VECIN, 1> input;
    TQue<TPosition::VECOUT, 1> output;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(input, 1, tile * sizeof(float));
    pipe.InitBuffer(output, 1, tile * sizeof(uint16_t));
    pipe.InitBuffer(scratch, 3 * tile * sizeof(int32_t));
    auto x = buffer(data, n);
    auto y = buffer<uint16_t>(dst, n);
    for (uint64_t off = GetBlockIdx() * tile; off < n; off += GetBlockNum() * tile) {
        const uint32_t count = n - off < tile ? n - off : tile;
        auto src = input.AllocTensor<float>();
        DataCopy(src, x[off], count);
        input.EnQue(src);
        auto in = input.DeQue<float>();
        auto out = output.AllocTensor<uint16_t>();
        convert(out, in, scratch.Get<int32_t>(), count, bf16);
        output.EnQue(out);
        input.FreeTensor(in);
        auto result = output.DeQue<uint16_t>();
        DataCopy(y[off], result, count);
        output.FreeTensor(result);
    }
}

// A dot product is invariant to the same permutation of both operands. Split
// each packed word into even and odd FP32 lanes instead of gathering halfwords.
__aicore__ inline void expand(TQue<TPosition::VECIN, 1>& queue, const GlobalTensor<uint16_t>& src,
                              const LocalTensor<uint16_t>& mask, const LocalTensor<float>& dst, uint32_t n) {
    auto raw = queue.AllocTensor<uint16_t>();
    DataCopy(raw, src, n);
    queue.EnQue(raw);
    auto row = queue.DeQue<uint16_t>();
    Muls(dst.ReinterpretCast<int32_t>(), row.ReinterpretCast<int32_t>(), 65536, n / 2);
    And(dst[n / 2].ReinterpretCast<uint16_t>(), row, mask, n);
    queue.FreeTensor(row);
}

// One BF16 scalar gate per token, applied to the entire down projection.
// Keep the dot and its sigmoid in UB rather than launching a one-row GEMV.
extern "C" __global__ __aicore__ void strata_shared_scale(GM_ADDR data, GM_ADDR weight, GM_ADDR dst, uint32_t width) {
    TPipe pipe;
    TQue<TPosition::VECIN, 1> input;
    TQue<TPosition::VECOUT, 1> output;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(input, 1, width * sizeof(float));
    pipe.InitBuffer(output, 1, width * sizeof(float));
    pipe.InitBuffer(scratch, (2 * width + width / 2 + 8) * sizeof(float));
    auto x = scratch.Get<float>();
    auto w = x[width];
    auto sum = w[width];
    auto mask = sum[8].ReinterpretCast<uint16_t>();
    Duplicate(mask.ReinterpretCast<int32_t>(), -65536, width / 2);
    expand(input, buffer<uint16_t>(data, width), mask, x, width);
    expand(input, buffer<uint16_t>(weight, width), mask, w, width);
    Mul(x, x, w, width);
    ReduceSum(sum, x, w, width);
    sigmoid(x, sum, w, 1);
    auto y = buffer(dst, width);
    auto src = input.AllocTensor<float>();
    DataCopy(src, y, width);
    input.EnQue(src);
    auto row = input.DeQue<float>();
    auto out = output.AllocTensor<float>();
    fence<HardEvent::V_S>();
    Muls(out, row, x.GetValue(0), width);
    input.FreeTensor(row);
    output.EnQue(out);
    auto result = output.DeQue<float>();
    DataCopy(y, result, width);
    output.FreeTensor(result);
}

extern "C" __global__ __aicore__ void strata_bf16_gemv(GM_ADDR data, GM_ADDR weights, GM_ADDR dst,
                                                      GM_ADDR weights2, GM_ADDR dst2, uint32_t width,
                                                      uint32_t rows, uint32_t rows2) {
    TPipe pipe;
    TQue<TPosition::VECIN, 1> input;
    TQue<TPosition::VECOUT, 1> output;
    TBuf<TPosition::VECCALC> mask_buf, scratch;
    const uint32_t chunk = width < max_width ? width : max_width;
    uint32_t batch = 1;
#ifdef STRATA_CANN_TILED_GEMV
    // GR Up, router, index projections and alpha/beta. The short final
    // Inject and the wide split reduction retain the scalar-tail path.
    if (width == 320) batch = 8;
    else if (width == 2560) batch = 2;
#endif
    const uint32_t extent = batch * chunk;
    pipe.InitBuffer(input, 1, extent * sizeof(uint16_t));
    pipe.InitBuffer(output, 1, 32);
    pipe.InitBuffer(mask_buf, chunk * sizeof(uint16_t));
    const uint32_t partial_pitch = (width + 511) / 512 * 8;
    pipe.InitBuffer(scratch, (batch * width + 2 * extent + 24 +
                              (batch > 1 ? 24 * partial_pitch : 0)) * sizeof(float));
    auto x = buffer<uint16_t>(data, width);
    auto w = buffer<uint16_t>(weights, rows * width);
    auto y = buffer(dst, rows);
    auto w2 = buffer<uint16_t>(weights2, rows2 * width);
    auto y2 = buffer(dst2, rows2);
    auto mask = mask_buf.Get<uint16_t>();
    Duplicate(mask.ReinterpretCast<int32_t>(), -65536, chunk / 2);
    auto activation = scratch.Get<float>();
    auto row = activation[batch * width];
    auto work = row[extent];
    auto sum = work[extent];
    auto out = sum[16];
    expand(input, x, mask, activation, chunk);
    if (width > chunk) expand(input, x[chunk], mask, activation[chunk], width - chunk);
#ifdef STRATA_CANN_TILED_GEMV
    auto partial = sum[batch > 1 ? 24 : 0];
    auto map = partial[batch > 1 ? 16 * partial_pitch : 0].ReinterpretCast<uint32_t>();
    if (batch > 1) {
        reduction_map(map, width / 64);
        for (uint32_t i = 1; i < batch; i *= 2) DataCopy(activation[i * width], activation, i * width);
    }
#endif
    // Each matrix ends on a whole block, except a short final Inject
    // matrix. Its only writer uses scalar stores and flushes the cache line.
    for (uint32_t r = GetBlockIdx() * 8; r < rows + rows2; r += GetBlockNum() * 8) {
        const uint32_t count = rows + rows2 - r < 8 ? rows + rows2 - r : 8;
#ifdef STRATA_CANN_TILED_GEMV
        if (batch > 1 && count == 8) {
            for (uint32_t i = 0; i < 8; i += batch) {
                auto raw = input.AllocTensor<uint16_t>();
                if (r < rows) DataCopy(raw, w[(r + i) * width], extent);
                else DataCopy(raw, w2[(r - rows + i) * width], extent);
                input.EnQue(raw);
                auto packed = input.DeQue<uint16_t>();
                for (uint32_t j = 0; j < extent; j += width) {
                    auto even = row[j].ReinterpretCast<int32_t>();
                    Muls(even, packed[j].ReinterpretCast<int32_t>(), 65536, width / 2);
                    And(row[j + width / 2].ReinterpretCast<uint16_t>(), packed[j], mask, width);
                }
                input.FreeTensor(packed);
                Mul(row, row, activation, extent);
                WholeReduceSum(partial[i * (width / 64)], row, 64, extent / 64, 1, 1, 8);
            }
            finish_dots(out, partial, map, width / 64);
            if (r < rows) store_row(output, y[r], out, count);
            else store_row(output, y2[r - rows], out, count);
            continue;
        }
#endif
        for (uint32_t i = 0; i < count; ++i) {
            for (uint32_t j = 0; j < width; j += chunk) {
                const uint32_t n = width - j < chunk ? width - j : chunk;
                if (r < rows) expand(input, w[(r + i) * width + j], mask, row, n);
                else expand(input, w2[(r - rows + i) * width + j], mask, row, n);
                Mul(row, row, activation[j], n);
                ReduceSum(sum[j ? 8 : 0], row, work, n);
                if (j) Add(sum, sum, sum[8], 1);
            }
            fence<HardEvent::V_S>();
            out.SetValue(i, sum.GetValue(0));
            fence<HardEvent::S_V>();
        }
        if (r < rows) store_row(output, y[r], out, count);
        else store_row(output, y2[r - rows], out, count);
    }
}
