#include "kernel_operator.h"
#include "fp32.hpp"

using namespace AscendC;
using namespace strata_cann;

// The 310P AI Core has vector FP32 sqrt and divide. Avoid the low-precision Rsqrt.
__aicore__ inline void normalize(const LocalTensor<float>& out, const LocalTensor<float>& x,
                                 const LocalTensor<float>& scratch, const LocalTensor<float>& sum,
                                 uint32_t count, float factor, float eps) {
    Mul(out, x, x, count);
    ReduceSum(sum, out, scratch, count);
    // RMS scales the sum by 1/cols; GDN uses the full sum. Epsilon comes after that choice.
    Muls(sum, sum, factor, 1);
    Adds(sum, sum, eps, 1);
    Sqrt(sum, sum, 1);
    const auto event = GetTPipePtr()->FetchEventID(HardEvent::V_S);
    SetFlag<HardEvent::V_S>(event);
    WaitFlag<HardEvent::V_S>(event);
    Duplicate(scratch, sum.GetValue(0), count);
    Div(out, x, scratch, count);
}

extern "C" __global__ __aicore__ void strata_fp32(GM_ADDR data, GM_ADDR aux, uint32_t kind, uint32_t n,
                                                 uint32_t width, float factor, float eps) {
    TPipe pipe;
    TQue<TPosition::VECIN, 1> input, second;
    TQue<TPosition::VECOUT, 1> output;
    TBuf<TPosition::VECCALC> scratch, sum;
    GlobalTensor<float> x, other;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(data), n);
    other.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(aux), kind == weighted_rms ? width : n);
    pipe.InitBuffer(input, 1, width * sizeof(float));
    pipe.InitBuffer(output, 1, width * sizeof(float));
    const bool binary = kind == add || kind == weighted_rms;
    if (binary) pipe.InitBuffer(second, 1, width * sizeof(float));
    if (kind == rms || kind == weighted_rms || kind == l2) {
        pipe.InitBuffer(scratch, width * sizeof(float));
        pipe.InitBuffer(sum, 32);
    }

    // Disjoint tiles: no other core can reload a value already modified in place.
    for (uint64_t offset = GetBlockIdx() * width; offset < n; offset += GetBlockNum() * width) {
        const uint32_t count = n - offset < width ? n - offset : width;
        auto src = input.AllocTensor<float>();
        DataCopy(src, x[offset], count);
        input.EnQue(src);
        if (binary) {
            auto rhs = second.AllocTensor<float>();
            DataCopy(rhs, other[kind == add ? offset : 0], count);
            second.EnQue(rhs);
        }

        auto in = input.DeQue<float>();
        auto out = output.AllocTensor<float>();
        if (kind == scale) {
            Muls(out, in, factor, count);
        } else if (kind == silu) {
            Silu(out, in, count);
        } else if (kind == add) {
            auto rhs = second.DeQue<float>();
            Add(out, in, rhs, count);
            second.FreeTensor(rhs);
        } else {
            normalize(out, in, scratch.Get<float>(), sum.Get<float>(), count, factor, eps);
            if (kind == weighted_rms) {
                auto weights = second.DeQue<float>();
                Mul(out, out, weights, count);
                second.FreeTensor(weights);
            }
        }
        output.EnQue(out);
        input.FreeTensor(in);
        auto result = output.DeQue<float>();
        DataCopy(x[offset], result, count);
        output.FreeTensor(result);
    }
}
