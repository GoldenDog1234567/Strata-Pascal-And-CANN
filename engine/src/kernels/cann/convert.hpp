#pragma once

#include "device.hpp"

namespace strata_cann {
#ifdef STRATA_CANN_TILED_GEMV
// One DMA output block holds eight row sums. Each row has 1..64 whole
// vectors. Keep the normal two-stage FP32 reduction order without moving
// each dot through the scalar pipeline. The second pass needs a block-aligned
// source stride, so only short/odd rows need the padding gather.
__aicore__ inline void reduction_map(const AscendC::LocalTensor<uint32_t>& map, uint32_t groups) {
    if (groups % 8 == 0) return;
    const uint32_t pitch = (groups + 7) / 8 * 8;
    for (uint32_t r = 0; r < 8; ++r)
        for (uint32_t j = 0; j < pitch; ++j)
            map.SetValue(r * pitch + j, (r * groups + (j < groups ? j : 0)) * 4);
    fence<AscendC::HardEvent::S_V>();
}

__aicore__ inline void finish_dots(const AscendC::LocalTensor<float>& out,
                                   const AscendC::LocalTensor<float>& partial,
                                   const AscendC::LocalTensor<uint32_t>& map, uint32_t groups) {
    const uint32_t pitch = (groups + 7) / 8 * 8;
    auto rows = partial;
    if (pitch != groups) {
        rows = partial[8 * pitch];
        Gather(rows, partial, map, 0, 8 * pitch);
    }
    WholeReduceSum(out, rows, groups, 8, 1, 1, pitch / 8);
}
#endif

// m200 bitwise ops use 16-bit lanes. Keep the two halves together for adds.
__aicore__ inline void mask_bits(const AscendC::LocalTensor<int32_t>& dst, const AscendC::LocalTensor<int32_t>& src,
                                int32_t mask, uint32_t n) {
    Duplicate(dst, mask, n);
    And(dst.ReinterpretCast<uint16_t>(), src.ReinterpretCast<uint16_t>(), dst.ReinterpretCast<uint16_t>(), 2 * n);
}

__aicore__ inline void high_halves(const AscendC::LocalTensor<uint16_t>& dst,
                                  const AscendC::LocalTensor<int32_t>& src, uint32_t n) {
    uint64_t kept = 0;
    GatherMask(dst, src.ReinterpretCast<uint16_t>(), 2, true, 2 * n, AscendC::GatherMaskParams{1, 1, 8, 0}, kept);
}

__aicore__ inline void convert(const AscendC::LocalTensor<uint16_t>& out, const AscendC::LocalTensor<float>& in,
                               const AscendC::LocalTensor<int32_t>& tmp, uint32_t n, bool bf16) {
    using namespace AscendC;
    const auto bits = in.ReinterpretCast<int32_t>();
    auto nan = tmp[n];
    auto work = tmp[2 * n];
    mask_bits(tmp, bits, 0x7fffffff, n);
    Adds(nan, tmp, -0x7f800000, n);
    Maxs(nan, nan, 0, n);
    Mins(nan, nan, 1, n);
    if (bf16) {
        // Round at bit 16, breaking ties at the lowest retained bit. NaNs
        // keep their sign and payload, with the quiet bit set and no carry.
        mask_bits(work, bits, 0x10000, n);
        Mins(work, work, 1, n);
        Adds(work, work, 0x7fff, n);
        Muls(tmp, nan, -0x8000, n);
        Add(work, work, tmp, n);
        Maxs(work, work, 0, n);
        Add(work, bits, work, n);
        Muls(nan, nan, 0x400000, n);
        auto rounded = work.ReinterpretCast<uint16_t>();
        Or(rounded, rounded, nan.ReinterpretCast<uint16_t>(), 2 * n);
        high_halves(out, work, n);
    } else {
        // Cast rounds finite values to nearest-even but can saturate on
        // overflow. Replace |x| >= 65520 with signed infinity or quiet NaN.
        Cast(out.ReinterpretCast<half>(), in, RoundMode::CAST_NONE, n);
        Adds(tmp, tmp, -0x477fefff, n);
        Maxs(tmp, tmp, 0, n);
        Mins(tmp, tmp, 1, n);
        Muls(tmp, tmp, -1, n);
        mask_bits(work, bits, int32_t(0x80000000u), n);
        Muls(nan, nan, 0x02000000, n);
        Adds(nan, nan, 0x7c000000, n);
        Add(work, work, nan, n);
        auto mask = nan.ReinterpretCast<uint16_t>();
        auto special = mask[n];
        high_halves(mask, tmp, n);
        high_halves(special, work, n);
        And(special, special, mask, n);
        Not(mask, mask, n);
        And(out, out, mask, n);
        Or(out, out, special, n);
    }
}
}  // namespace strata_cann
