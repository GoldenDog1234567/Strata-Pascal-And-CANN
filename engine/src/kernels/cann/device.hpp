#pragma once

#include "kernel_operator.h"
#include "fp32.hpp"

namespace strata_cann {
// Queues order DMA and vector work. Scalar accesses to UB need their own handoff.
template <AscendC::HardEvent event>
__aicore__ inline void fence() {
    const auto id = GetTPipePtr()->FetchEventID(event);
    AscendC::SetFlag<event>(id);
    AscendC::WaitFlag<event>(id);
}

template <typename T = float>
__aicore__ inline AscendC::GlobalTensor<T> buffer(GM_ADDR addr, uint32_t count) {
    AscendC::GlobalTensor<T> t;
    t.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(addr), count);
    return t;
}

// The 310P AI Core has vector FP32 sqrt and divide. Avoid the low-precision Rsqrt.
__aicore__ inline void normalize(const AscendC::LocalTensor<float>& out, const AscendC::LocalTensor<float>& x,
                                 const AscendC::LocalTensor<float>& scratch, const AscendC::LocalTensor<float>& sum,
                                 uint32_t count, float factor, float eps) {
    using namespace AscendC;
    Mul(out, x, x, count);
    ReduceSum(sum, out, scratch, count);
    Muls(sum, sum, factor, 1);
    Adds(sum, sum, eps, 1);
    Sqrt(sum, sum, 1);
    fence<HardEvent::V_S>();
    Duplicate(scratch, sum.GetValue(0), count);
    Div(out, x, scratch, count);
}

__aicore__ inline void sigmoid(const AscendC::LocalTensor<float>& dst, const AscendC::LocalTensor<float>& x,
                               const AscendC::LocalTensor<float>& tmp, uint32_t count) {
    Maxs(tmp, x, -87.0f, count);
    Muls(tmp, tmp, -1.0f, count);
    Exp(tmp, tmp, count);
    Adds(tmp, tmp, 1.0f, count);
    Duplicate(dst, 1.0f, count);
    Div(dst, dst, tmp, count);
}

__aicore__ inline void rotate(const AscendC::LocalTensor<float>& out, const AscendC::LocalTensor<float>& in,
                              const AscendC::LocalTensor<float>& c, const AscendC::LocalTensor<float>& s,
                              const AscendC::LocalTensor<float>& tmp, uint32_t width, uint32_t pairs) {
    auto b = in[pairs];
    Mul(out, in, c, pairs);
    Mul(tmp, b, s, pairs);
    Sub(out, out, tmp, pairs);
    Mul(out[pairs], in, s, pairs);
    Mul(tmp, b, c, pairs);
    Add(out[pairs], out[pairs], tmp, pairs);
    if (width > 2 * pairs) DataCopy(out[2 * pairs], in[2 * pairs], width - 2 * pairs);
}

// Write an unpadded 32-bit row. The last DMA block ends at the row boundary.
// Rows shorter than one block must have a single writer per GM cache line.
template <typename T>
__aicore__ inline void store_row(AscendC::TQue<AscendC::TPosition::VECOUT, 1>& queue, AscendC::GlobalTensor<T> dst,
                                 const AscendC::LocalTensor<T>& src, uint32_t n) {
    using namespace AscendC;
    const uint32_t full = n / 8 * 8;
    if (!full) {
        fence<HardEvent::V_S>();
        for (uint32_t i = 0; i < n; ++i) dst.SetValue(i, src.GetValue(i));
        DataCacheCleanAndInvalid<T, CacheLine::ENTIRE_DATA_CACHE>(dst);
        fence<HardEvent::S_V>();
        return;
    }
    auto out = queue.AllocTensor<T>();
    DataCopy(out, src, full);
    if (full < n) {
        fence<HardEvent::V_S>();
        for (uint32_t i = 0; i < 8; ++i) out.SetValue(full + i, src.GetValue(n - 8 + i));
        fence<HardEvent::S_V>();
    }
    queue.EnQue(out);
    auto result = queue.DeQue<T>();
    DataCopy(dst, result, full);
    if (full < n) {
        PipeBarrier<PIPE_MTE3>();
        DataCopy(dst[n - 8], result[full], 8);
    }
    queue.FreeTensor(result);
}
}  // namespace strata_cann
