// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// src/kernels/cuda/strata_pascal_dp4a.cuh
// Pascal Q8_0 kernel and Q4_K dispatch for sm_60/61/62.
//
// Targets Tesla P40 / GTX 1080 Ti (sm_61 hardware __dp4a) and Tesla P100 (sm_60 software vmad via STRATA_DP4A):
//   - Uses Strata's Q81Block (half2 ds; int8_t qs[32]), STRATA_DP4A, and exact zero-I2F 0x4B400000 bias conversion.
//   - 4-row x 4-column register tiling amortizes activation loads across 4 output rows per warp and weight loads
//     across up to 4 verify/prefill token columns simultaneously, with zero local arrays and zero register spills.
//   - 100% cleanroom: zero third-party types, zero copied codebook arrays.
#pragma once

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)

#include "strata/core/per_device_flag.hpp"
#include "strata/kernels/dp4a.hpp"
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdlib>

namespace strata::kernels::pascal_dp4a {

struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36, "Strata Q81Block layout");

__device__ __forceinline__ float i2f_magic(int32_t v) {
    return __uint_as_float(0x4B400000u + static_cast<uint32_t>(v)) - 12582912.0f;
}

__device__ __forceinline__ float warp_sum_p(float v) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ uint32_t ld_u32_unaligned(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

// 4-row x NC-column DP4A Q8_0 kernel (1 warp = 4 output rows, 4 warps = 16 rows/CTA).
// Each lane handles 1 of 32 blocks per step (or strided across nb blocks), 8 DP4A ops per block.
template <int NC>
__global__ void __launch_bounds__(128)
k_pascal_q80_dp4a_4x(const uint8_t* __restrict__ w_q80,
                     const Q81Block* __restrict__ x_q81,
                     float* __restrict__ y_f32,
                     int n_in, int n_out) {
    constexpr int kR = 4;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * 4 + warp) * kR;
    if (row0 >= n_out) return;
    const int nb = n_in >> 5;

    float acc[kR][NC];
#pragma unroll
    for (int r = 0; r < kR; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[r][c] = 0.0f;

    for (int b = lane; b < nb; b += 32) {
        int32_t xq[NC][8];
        float dx[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81Block& xb = x_q81[static_cast<size_t>(c) * nb + b];
            dx[c] = __low2float(xb.ds);
            const int32_t* xp = reinterpret_cast<const int32_t*>(xb.qs);
#pragma unroll
            for (int i = 0; i < 8; ++i) xq[c][i] = xp[i];
        }
#pragma unroll
        for (int r = 0; r < kR; ++r) {
            const int gr = row0 + r;
            if (gr >= n_out) break;
            const uint8_t* blk = w_q80 + (static_cast<size_t>(gr) * nb + b) * 34u;
            const uint16_t db = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
            const float dw = __half2float(__ushort_as_half(db));
            int32_t wv[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) wv[i] = static_cast<int32_t>(ld_u32_unaligned(blk + 2 + i * 4));
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                int32_t s = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) s = STRATA_DP4A(wv[i], xq[c][i], s);
                acc[r][c] = fmaf(dw * dx[c], i2f_magic(s), acc[r][c]);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < kR; ++r) {
        const int gr = row0 + r;
        if (gr >= n_out) break;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float sum = warp_sum_p(acc[r][c]);
            if (lane == 0) y_f32[static_cast<size_t>(c) * n_out + gr] = sum;
        }
    }
}

inline int pascal_dp4a_mode() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_PASCAL_DP4A");
        if (v && v[0] == '0') return 0;
        return v && v[0] == '2' && !v[1] ? 2 : 1;
    }();
    return env;
}

inline bool launch_pascal_q80(const void* weights, const void* x_q8_1, float* y,
                              int n_in, int n_out, int ncols, cudaStream_t s) {
    if (!pascal_dp4a_mode() || ncols < 1 || ncols > 4 || (n_in & 31) != 0 || n_out <= 0) return false;
    const unsigned grid = static_cast<unsigned>((n_out + 15) / 16);
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    switch (ncols) {
        case 1: k_pascal_q80_dp4a_4x<1><<<grid, 128, 0, s>>>(w, x, y, n_in, n_out); return true;
        case 2: k_pascal_q80_dp4a_4x<2><<<grid, 128, 0, s>>>(w, x, y, n_in, n_out); return true;
        case 3: k_pascal_q80_dp4a_4x<3><<<grid, 128, 0, s>>>(w, x, y, n_in, n_out); return true;
        case 4: k_pascal_q80_dp4a_4x<4><<<grid, 128, 0, s>>>(w, x, y, n_in, n_out); return true;
        default: return false;
    }
}

inline int q4k_mode() {
    static strata::core::PerDeviceFlag<> is_pascal, native_dot;
    int dev = 0;
    const int mode = pascal_dp4a_mode();
    if (!mode || cudaGetDevice(&dev) != cudaSuccess) return 0;
    const auto capability = [](int d, cudaDeviceAttr attr) {
        int value = -1;
        if (cudaDeviceGetAttribute(&value, attr, d) != cudaSuccess) {
            (void) cudaGetLastError();
            return -1;
        }
        return value;
    };
    if (!is_pascal.get(dev, [&](int d) { return capability(d, cudaDevAttrComputeCapabilityMajor) == 6; })) return 0;
    if (mode == 2 && native_dot.get(dev, [&](int d) { return capability(d, cudaDevAttrComputeCapabilityMinor) >= 1; })) return 2;
    return 1;
}

}  // namespace strata::kernels::pascal_dp4a

#endif  // !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
