// src/prefill/dense_dp4a.cuh - Tiled __dp4a dense prefill GEMM for non-TC CUDA GPUs (sm_61 / TU116 / TU117).
#pragma once

#if !defined(__HIPCC__)
#include "strata/prefill/dense_dp4a_rule.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::prefill::dense_dp4a {

// Symmetric Q8_0 and Q6_K have no minimum term. They need neither a second
// warp reduction nor a scratch plane for the sums of the original activations.
template <bool NeedSum>
__global__ void __launch_bounds__(256) quantize_f16_to_q8_dense_kernel(
    const uint16_t* __restrict__ X_f16,
    int8_t*         __restrict__ X_q8,
    float*          __restrict__ X_sc,
    float*          __restrict__ X_sum,
    int64_t total_blocks
) {
    const int64_t blk = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (blk >= total_blocks) return;
    const int lane = threadIdx.x & 31;
    const uint16_t h_raw = X_f16[blk * 32 + lane];
    const float v = __half2float(*reinterpret_cast<const __half*>(&h_raw));
    float amax = fabsf(v);
    float sum_v = v;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax  = fmaxf(amax,  __shfl_xor_sync(0xffffffffu, amax,  off));
        if constexpr (NeedSum) sum_v += __shfl_xor_sync(0xffffffffu, sum_v, off);
    }
    const float sc  = amax > 0.0f ? (amax / 127.0f) : 0.0f;
    const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv);
    q = max(-127, min(127, q));
    X_q8[blk * 32 + lane] = (int8_t)q;
    if (lane == 0) {
        X_sc[blk] = sc;
        if constexpr (NeedSum) X_sum[blk] = sum_v;
    }
}

__device__ __forceinline__ int32_t dp4a_s8(int32_t a, int32_t b, int32_t c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    const int8_t* pa = reinterpret_cast<const int8_t*>(&a);
    const int8_t* pb = reinterpret_cast<const int8_t*>(&b);
    return c + int32_t(pa[0]) * int32_t(pb[0]) + int32_t(pa[1]) * int32_t(pb[1])
             + int32_t(pa[2]) * int32_t(pb[2]) + int32_t(pa[3]) * int32_t(pb[3]);
#endif
}

__device__ __forceinline__ void get_scale_min_k4_dev(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 15) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// With 16 lanes across a tile, consecutive columns per lane put two distinct
// weight rows in each shared bank (4 * 9 words apart). On Pascal, interleave
// the four columns instead: consecutive lanes read distinct banks and store
// adjacent FP32 values. The order of the products within each dot is unchanged.
template <int Cols = 4>
__device__ __forceinline__ int weight_row(int tx, int j) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 610 || __CUDA_ARCH__ == 620)
    return tx + 16 * j;
#else
    return tx * Cols + j;
#endif
}

// A Q4_K/Q5_K row and each of its 32-byte groups keep the block alignment.
// Expand four low nibbles and (for Q5_K) four high bits in parallel.
template <int GTYPE>
__device__ __forceinline__ uint32_t unpack_k4(uint32_t qs, uint32_t qh, int ib) {
    uint32_t word = (qs >> ((ib & 1) * 4)) & 0x0f0f0f0fu;
    if constexpr (GTYPE == 13) word |= ((qh >> ib) & 0x01010101u) << 4;
    return word;
}

// Q6_K blocks are 210 bytes, so only assume two-byte alignment. Set each
// byte's top bit before subtracting the bias to prevent inter-byte borrows.
__device__ __forceinline__ uint32_t unpack_k6(const uint8_t* lo, const uint8_t* hi, int part) {
    const auto* l = reinterpret_cast<const uint16_t*>(lo);
    const auto* h = reinterpret_cast<const uint16_t*>(hi);
    const uint32_t ql = l[0] | (uint32_t(l[1]) << 16);
    const uint32_t qh = h[0] | (uint32_t(h[1]) << 16);
    const uint32_t raw = ((ql >> (part >= 2 ? 4 : 0)) & 0x0f0f0f0fu) | (((qh >> (part * 2)) & 0x03030303u) << 4);
    return (raw + 0x60606060u) ^ 0x80808080u;
}

// Each thread produces four rows by Cols columns. The 32x32 variant trades
// some reuse for more independent blocks on short Pascal prompts.
template <int GTYPE, int Cols = 4>
__global__ void __launch_bounds__(256) dense_kquant_dp4a_prefill_kernel(
    const uint8_t* __restrict__ W_blocks,
    const int8_t*  __restrict__ X_q8,
    const float*   __restrict__ X_sc,
    const float*   __restrict__ X_sum,
    float*         __restrict__ Y,
    int64_t T, int64_t N, int64_t K, int64_t ldy, float beta
) {
    constexpr int tile = 16 * Cols;
    const int64_t bn = (int64_t)blockIdx.x * tile;
    const int64_t bm = (int64_t)blockIdx.y * tile;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * 16 + tx;

    const int64_t n_sub = K >> 5;
    const size_t w_row_bytes =
        (GTYPE == 8)  ? (size_t)n_sub * 34u :
        (GTYPE == 12) ? (size_t)(K >> 8) * 144u :
        (GTYPE == 13) ? (size_t)(K >> 8) * 176u :
                        (size_t)(K >> 8) * 210u;

    __shared__ int32_t sX[tile][9];
    __shared__ int32_t sW[tile][9];
    __shared__ float   sXs[tile];
    __shared__ float   sXsum[tile];
    __shared__ float   sWs[tile];
    __shared__ float   sWm[tile];

    float acc[4][Cols] = {};

    const int r_load = tid >> 2;
    const int c_load = (tid & 3) << 1;
    const int64_t m_row = bm + r_load;
    const int64_t n_row = bn + r_load;

    for (int64_t sub = 0; sub < n_sub; ++sub) {
        if (m_row < T) {
            const int32_t* xptr = reinterpret_cast<const int32_t*>(X_q8 + (size_t)m_row * (size_t)K + (size_t)(sub << 5));
            if constexpr (GTYPE == 12 || GTYPE == 13) {
                const int2 pair = *reinterpret_cast<const int2*>(xptr + c_load);
                sX[r_load][c_load]     = pair.x;
                sX[r_load][c_load + 1] = pair.y;
            } else {
                sX[r_load][c_load]     = xptr[c_load];
                sX[r_load][c_load + 1] = xptr[c_load + 1];
            }
            if (c_load == 0) {
                sXs[r_load] = X_sc[(size_t)m_row * (size_t)n_sub + (size_t)sub];
                if (GTYPE == 12 || GTYPE == 13)
                    sXsum[r_load] = X_sum[(size_t)m_row * (size_t)n_sub + (size_t)sub];
            }
        } else {
            sX[r_load][c_load]     = 0;
            sX[r_load][c_load + 1] = 0;
            if (c_load == 0) { sXs[r_load] = 0.0f; sXsum[r_load] = 0.0f; }
        }

        if (n_row < N) {
            if constexpr (GTYPE == 8) {
                const uint8_t* blk = W_blocks + (size_t)n_row * w_row_bytes + (size_t)sub * 34u;
                if (c_load == 0) {
                    uint16_t d_raw = *reinterpret_cast<const uint16_t*>(blk);
                    sWs[r_load] = __half2float(*reinterpret_cast<const __half*>(&d_raw));
                }
                const uint16_t* q16 = reinterpret_cast<const uint16_t*>(blk + 2 + c_load * 4);
                sW[r_load][c_load]     = (int32_t)((uint32_t)q16[0] | ((uint32_t)q16[1] << 16));
                sW[r_load][c_load + 1] = (int32_t)((uint32_t)q16[2] | ((uint32_t)q16[3] << 16));
            } else if constexpr (GTYPE == 12 || GTYPE == 13) {
                const int64_t sb = sub >> 3;
                const int ib = (int)(sub & 7);
                const int g = ib >> 1;
                const uint8_t* blk = W_blocks + (size_t)n_row * w_row_bytes + (size_t)sb * (GTYPE == 12 ? 144u : 176u);
                if (c_load == 0) {
                    uint16_t d_raw  = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
                    uint16_t dm_raw = (uint16_t)blk[2] | ((uint16_t)blk[3] << 8);
                    int sc = 0, mn = 0;
                    get_scale_min_k4_dev(ib, blk + 4, sc, mn);
                    sWs[r_load] = __half2float(*reinterpret_cast<const __half*>(&d_raw))  * (float)sc;
                    sWm[r_load] = __half2float(*reinterpret_cast<const __half*>(&dm_raw)) * (float)mn;
                }
                const uint8_t* qs = blk + (GTYPE == 12 ? 16 : 48) + g * 32 + c_load * 4;
                const uint8_t* qh = blk + 16 + c_load * 4;
                const uint2 lo = *reinterpret_cast<const uint2*>(qs);
                uint2 hi = {};
                if constexpr (GTYPE == 13) hi = *reinterpret_cast<const uint2*>(qh);
                sW[r_load][c_load]     = unpack_k4<GTYPE>(lo.x, hi.x, ib);
                sW[r_load][c_load + 1] = unpack_k4<GTYPE>(lo.y, hi.y, ib);
            } else if constexpr (GTYPE == 14) {
                const int64_t sb = sub >> 3;
                const int ib = (int)(sub & 7);
                const int n_half = ib >> 2;
                const int q_part = ib & 3;
                const uint8_t* blk = W_blocks + (size_t)n_row * w_row_bytes + (size_t)sb * 210u;
                if (c_load == 0) {
                    uint16_t d_raw = (uint16_t)blk[208] | ((uint16_t)blk[209] << 8);
                    float d = __half2float(*reinterpret_cast<const __half*>(&d_raw));
                    const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
                    int s_idx = 8 * n_half + 2 * q_part;
                    sWs[r_load] = d * (float)sc[s_idx];
                    sWm[r_load] = d * (float)sc[s_idx + 1];
                }
                const uint8_t* ql = blk + 64 * n_half + ((q_part & 1) ? 32 : 0) + c_load * 4;
                const uint8_t* qh = blk + 128 + 32 * n_half + c_load * 4;
                sW[r_load][c_load]     = unpack_k6(ql, qh, q_part);
                sW[r_load][c_load + 1] = unpack_k6(ql + 4, qh + 4, q_part);
            }
        } else {
            sW[r_load][c_load]     = 0;
            sW[r_load][c_load + 1] = 0;
            if (c_load == 0) { sWs[r_load] = 0.0f; sWm[r_load] = 0.0f; }
        }
        __syncthreads();

        if constexpr (GTYPE == 14) {
            static_assert(Cols == 4);
            int32_t iacc0[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
            int32_t iacc1[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
            #pragma unroll
            for (int k4 = 0; k4 < 4; ++k4) {
                int32_t a0 = sX[ty * 4 + 0][k4], a1 = sX[ty * 4 + 1][k4], a2 = sX[ty * 4 + 2][k4], a3 = sX[ty * 4 + 3][k4];
                int32_t b0 = sW[weight_row(tx, 0)][k4], b1 = sW[weight_row(tx, 1)][k4], b2 = sW[weight_row(tx, 2)][k4], b3 = sW[weight_row(tx, 3)][k4];
                iacc0[0][0] = dp4a_s8(a0, b0, iacc0[0][0]); iacc0[0][1] = dp4a_s8(a0, b1, iacc0[0][1]); iacc0[0][2] = dp4a_s8(a0, b2, iacc0[0][2]); iacc0[0][3] = dp4a_s8(a0, b3, iacc0[0][3]);
                iacc0[1][0] = dp4a_s8(a1, b0, iacc0[1][0]); iacc0[1][1] = dp4a_s8(a1, b1, iacc0[1][1]); iacc0[1][2] = dp4a_s8(a1, b2, iacc0[1][2]); iacc0[1][3] = dp4a_s8(a1, b3, iacc0[1][3]);
                iacc0[2][0] = dp4a_s8(a2, b0, iacc0[2][0]); iacc0[2][1] = dp4a_s8(a2, b1, iacc0[2][1]); iacc0[2][2] = dp4a_s8(a2, b2, iacc0[2][2]); iacc0[2][3] = dp4a_s8(a2, b3, iacc0[2][3]);
                iacc0[3][0] = dp4a_s8(a3, b0, iacc0[3][0]); iacc0[3][1] = dp4a_s8(a3, b1, iacc0[3][1]); iacc0[3][2] = dp4a_s8(a3, b2, iacc0[3][2]); iacc0[3][3] = dp4a_s8(a3, b3, iacc0[3][3]);
            }
            #pragma unroll
            for (int k4 = 4; k4 < 8; ++k4) {
                int32_t a0 = sX[ty * 4 + 0][k4], a1 = sX[ty * 4 + 1][k4], a2 = sX[ty * 4 + 2][k4], a3 = sX[ty * 4 + 3][k4];
                int32_t b0 = sW[weight_row(tx, 0)][k4], b1 = sW[weight_row(tx, 1)][k4], b2 = sW[weight_row(tx, 2)][k4], b3 = sW[weight_row(tx, 3)][k4];
                iacc1[0][0] = dp4a_s8(a0, b0, iacc1[0][0]); iacc1[0][1] = dp4a_s8(a0, b1, iacc1[0][1]); iacc1[0][2] = dp4a_s8(a0, b2, iacc1[0][2]); iacc1[0][3] = dp4a_s8(a0, b3, iacc1[0][3]);
                iacc1[1][0] = dp4a_s8(a1, b0, iacc1[1][0]); iacc1[1][1] = dp4a_s8(a1, b1, iacc1[1][1]); iacc1[1][2] = dp4a_s8(a1, b2, iacc1[1][2]); iacc1[1][3] = dp4a_s8(a1, b3, iacc1[1][3]);
                iacc1[2][0] = dp4a_s8(a2, b0, iacc1[2][0]); iacc1[2][1] = dp4a_s8(a2, b1, iacc1[2][1]); iacc1[2][2] = dp4a_s8(a2, b2, iacc1[2][2]); iacc1[2][3] = dp4a_s8(a2, b3, iacc1[2][3]);
                iacc1[3][0] = dp4a_s8(a3, b0, iacc1[3][0]); iacc1[3][1] = dp4a_s8(a3, b1, iacc1[3][1]); iacc1[3][2] = dp4a_s8(a3, b2, iacc1[3][2]); iacc1[3][3] = dp4a_s8(a3, b3, iacc1[3][3]);
            }
            const float xs0 = sXs[ty * 4 + 0], xs1 = sXs[ty * 4 + 1], xs2 = sXs[ty * 4 + 2], xs3 = sXs[ty * 4 + 3];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float ws0 = sWs[weight_row(tx, j)];
                const float ws1 = sWm[weight_row(tx, j)];
                acc[0][j] += xs0 * ((float)iacc0[0][j] * ws0 + (float)iacc1[0][j] * ws1);
                acc[1][j] += xs1 * ((float)iacc0[1][j] * ws0 + (float)iacc1[1][j] * ws1);
                acc[2][j] += xs2 * ((float)iacc0[2][j] * ws0 + (float)iacc1[2][j] * ws1);
                acc[3][j] += xs3 * ((float)iacc0[3][j] * ws0 + (float)iacc1[3][j] * ws1);
            }
        } else {
            int32_t iacc[4][Cols] = {};
            #pragma unroll
            for (int k4 = 0; k4 < 8; ++k4) {
                #pragma unroll
                for (int j = 0; j < Cols; ++j) {
                    const int32_t b = sW[weight_row<Cols>(tx, j)][k4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        iacc[i][j] = dp4a_s8(sX[ty * 4 + i][k4], b, iacc[i][j]);
                }
            }
            const float xs0 = sXs[ty * 4 + 0], xs1 = sXs[ty * 4 + 1], xs2 = sXs[ty * 4 + 2], xs3 = sXs[ty * 4 + 3];
            const float xm0 = (GTYPE == 12 || GTYPE == 13) ? sXsum[ty * 4 + 0] : 0.0f;
            const float xm1 = (GTYPE == 12 || GTYPE == 13) ? sXsum[ty * 4 + 1] : 0.0f;
            const float xm2 = (GTYPE == 12 || GTYPE == 13) ? sXsum[ty * 4 + 2] : 0.0f;
            const float xm3 = (GTYPE == 12 || GTYPE == 13) ? sXsum[ty * 4 + 3] : 0.0f;
            #pragma unroll
            for (int j = 0; j < Cols; ++j) {
                const float ws = sWs[weight_row<Cols>(tx, j)];
                const float wm = (GTYPE == 12 || GTYPE == 13) ? sWm[weight_row<Cols>(tx, j)] : 0.0f;
                acc[0][j] += (float)iacc[0][j] * (xs0 * ws) - xm0 * wm;
                acc[1][j] += (float)iacc[1][j] * (xs1 * ws) - xm1 * wm;
                acc[2][j] += (float)iacc[2][j] * (xs2 * ws) - xm2 * wm;
                acc[3][j] += (float)iacc[3][j] * (xs3 * ws) - xm3 * wm;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int64_t m = bm + ty * 4 + i;
        if (m >= T) continue;
        #pragma unroll
        for (int j = 0; j < Cols; ++j) {
            const int64_t n = bn + weight_row<Cols>(tx, j);
            if (n >= N) continue;
            const size_t idx = (size_t)m * (size_t)ldy + (size_t)n;
            if (beta == 0.0f) Y[idx] = acc[i][j];
            else Y[idx] = acc[i][j] + beta * Y[idx];
        }
    }
}

// Cache the enabled architecture, not just a process-wide tile choice.
inline int enabled_cc(int dev) {
    static std::atomic<int> per_dev[16] = {}; // 0 = unknown, -1 = off
    const int cc = per_dev[dev].load(std::memory_order_relaxed);
    if (cc) return cc;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return -1;
    const int env = parse_env(std::getenv("STRATA_PREFILL_DENSE_DP4A"));
    const bool on = enabled(env, prop.major, prop.minor, prop.name);
    const int result = on ? prop.major * 10 + prop.minor : -1;
    per_dev[dev].store(result, std::memory_order_relaxed);
    return result;
}

// Q4_K and Q5_K store adjacent groups of 32 in the same 32 bytes. Stage
// both groups together: one weight fetch and two barriers per 64 inputs.
// Keep the two FP32 updates separate and in the original order.
template<int GTYPE, int Rows>
__global__ void __launch_bounds__(256) pascal_k45_pair(
    const uint8_t* __restrict__ w, const int4* __restrict__ x,
    const float* __restrict__ xs, const float* __restrict__ xsum, float* __restrict__ y,
    int T, int N, int K, int64_t ldy, float beta) {
    static_assert(GTYPE == 12 || GTYPE == 13);
    constexpr int M = 16 * Rows, bytes = GTYPE == 12 ? 144 : 176;
    const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
    const int m0 = blockIdx.y * M, n0 = blockIdx.x * 64;
    const int r = tid / 4, lane = tid % 4, ns = K / 32;
    __shared__ int4 sx[2][M][2];
    __shared__ int sw[2][64][9];  // odd stride: adjacent columns read different banks
    __shared__ float sxs[2][M], sxsum[2][M], sws[2][64], swm[2][64];
    float acc[Rows][4] = {};
    for (int s = 0; s < ns; s += 2) {
        // Four lanes stage 64 Q8 bytes. The scales and original sums are
        // loaded by contiguous threads, not by one lane in every four.
        if (r < M) {
            const int group = s + lane / 2;
            const int idx = 2 * ((m0 + r) * ns + group) + lane % 2;
            sx[lane / 2][r][lane % 2] = m0 + r < T ? x[idx] : int4{};
        }
        if (tid < 2 * M) {
            const int i = tid % M, h = tid / M, idx = (m0 + i) * ns + s + h;
            sxs[h][i] = m0 + i < T ? xs[idx] : 0.0f;
            sxsum[h][i] = m0 + i < T ? xsum[idx] : 0.0f;
        }
        const int n = n0 + r, j = s % 8;
        const auto* p = w + (size_t(n < N ? n : 0) * (K / 256) + s / 8) * bytes;
        uint2 lo = {}, hi = {};
        if (n < N) {
            lo = reinterpret_cast<const uint2*>(p + (GTYPE == 12 ? 16 : 48) + 16 * j)[lane];
            if constexpr (GTYPE == 13) hi = reinterpret_cast<const uint2*>(p + 16)[lane];
        }
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            sw[h][r][2 * lane]     = unpack_k4<GTYPE>(lo.x, hi.x, j + h);
            sw[h][r][2 * lane + 1] = unpack_k4<GTYPE>(lo.y, hi.y, j + h);
        }
        if (lane == 0) {
            // Each 16-bit load covers two adjacent scales or minima.
            const auto* scales = reinterpret_cast<const uint16_t*>(p + 4) + (j / 2) % 2;
            const unsigned a = scales[0], b = scales[2], c = scales[4];
            const unsigned sc = j < 4 ? a & 0x3f3f : ((a & 0xc0c0) >> 2) | (c & 0x0f0f);
            const unsigned mn = j < 4 ? b & 0x3f3f : ((b & 0xc0c0) >> 2) | ((c >> 4) & 0x0f0f);
            const float2 dm = __half22float2(*reinterpret_cast<const half2*>(p));
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                sws[h][r] = dm.x * float((sc >> (8 * h)) & 255);
                swm[h][r] = dm.y * float((mn >> (8 * h)) & 255);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            int dots[Rows][4] = {};
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                #pragma unroll
                for (int col = 0; col < 4; ++col) {
                    const int b = sw[h][tx + 16 * col][k];
                    #pragma unroll
                    for (int i = 0; i < Rows; ++i) {
                        const int a = reinterpret_cast<const int*>(sx[h][ty + 16 * i])[k];
                        dots[i][col] = dp4a_s8(a, b, dots[i][col]);
                    }
                }
            }
            #pragma unroll
            for (int col = 0; col < 4; ++col) {
                #pragma unroll
                for (int i = 0; i < Rows; ++i) {
                    const int mi = ty + 16 * i, nj = tx + 16 * col;
                    acc[i][col] += float(dots[i][col]) * (sxs[h][mi] * sws[h][nj]) - sxsum[h][mi] * swm[h][nj];
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < Rows; ++i) {
        #pragma unroll
        for (int col = 0; col < 4; ++col) {
            const int m = m0 + ty + 16 * i, n = n0 + tx + 16 * col;
            if (m < T && n < N) {
                const size_t idx = m * ldy + n;
                y[idx] = beta == 0.0f ? acc[i][col] : acc[i][col] + beta * y[idx];
            }
        }
    }
}

inline bool try_run(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y,
                    int64_t T, int64_t N, int64_t K, int64_t ldy, float beta, int64_t ldx,
                    void* scratch, int64_t scratch_elems, void* stream) {
    if (!shape_ok(ggml_type, T, N, K, ldx)) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    const int cc = enabled_cc(dev);
    if (cc < 0) return false;
    const bool need_sum = ggml_type == 12 || ggml_type == 13;
    if (!scratch || scratch_elems <= 0 || (reinterpret_cast<uintptr_t>(scratch) & 7u) ||
        (reinterpret_cast<uintptr_t>(W_blocks) & (need_sum ? 7u : 1u))) return false;
    const size_t q8_bytes    = (((size_t)T * (size_t)K) + 255u) & ~size_t(255u);
    const size_t sc_bytes    = (((size_t)T * (size_t)(K / 32) * sizeof(float)) + 255u) & ~size_t(255u);
    const size_t sum_bytes   = need_sum ? sc_bytes : 0;
    const size_t avail_bytes = (size_t)scratch_elems * 2u;
    if (q8_bytes + sc_bytes + sum_bytes > avail_bytes) return false;

    auto* base  = reinterpret_cast<uint8_t*>(scratch);
    auto* x_q8  = reinterpret_cast<int8_t*>(base);
    auto* x_sc  = reinterpret_cast<float*>(base + q8_bytes);
    auto* x_sum = need_sum ? reinterpret_cast<float*>(base + q8_bytes + sc_bytes) : nullptr;
    const int64_t total_blocks = T * (K / 32);
    const unsigned q_grid = (unsigned)((total_blocks + 7) / 8);
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (need_sum) quantize_f16_to_q8_dense_kernel<true> <<<q_grid, 256, 0, cs>>>(X, x_q8, x_sc, x_sum, total_blocks);
    else          quantize_f16_to_q8_dense_kernel<false><<<q_grid, 256, 0, cs>>>(X, x_q8, x_sc, x_sum, total_blocks);
    if (cudaGetLastError() != cudaSuccess) return false;

    const int64_t out_ldy = ldy > 0 ? ldy : N;
    const bool pascal_k45 = (cc == 61 || cc == 62) && need_sum;
    // The paired kernel uses int4 loads and 32-bit activation offsets.
    const bool paired = pascal_k45 && T > 32 && !(reinterpret_cast<uintptr_t>(scratch) & 15u) &&
                        T <= 65535 * 64 && N <= INT32_MAX && K <= INT32_MAX && (T + 63) * (K / 16) <= INT32_MAX;
    const bool small = !paired && pascal_k45 && (T == 32 || (T <= 64 && N <= 512));
    const unsigned tile = small ? 32 : 64;
    const unsigned rows = paired && T <= 48 ? 48 : tile;
    const dim3 grid((unsigned)((N + tile - 1) / tile), (unsigned)((T + rows - 1) / rows));
    const dim3 block(16, tile / 4);
    const auto* wb = reinterpret_cast<const uint8_t*>(W_blocks);
    if (paired) {
        const auto* x = reinterpret_cast<const int4*>(x_q8);
        if (ggml_type == 12) {
            if (rows == 48) pascal_k45_pair<12, 3><<<grid, block, 0, cs>>>(wb, x, x_sc, x_sum, Y, T, N, K, out_ldy, beta);
            else            pascal_k45_pair<12, 4><<<grid, block, 0, cs>>>(wb, x, x_sc, x_sum, Y, T, N, K, out_ldy, beta);
        } else {
            if (rows == 48) pascal_k45_pair<13, 3><<<grid, block, 0, cs>>>(wb, x, x_sc, x_sum, Y, T, N, K, out_ldy, beta);
            else            pascal_k45_pair<13, 4><<<grid, block, 0, cs>>>(wb, x, x_sc, x_sum, Y, T, N, K, out_ldy, beta);
        }
    }
    else if (small && ggml_type == 12) dense_kquant_dp4a_prefill_kernel<12, 2><<<grid, block, 0, cs>>>(wb, x_q8, x_sc, x_sum, Y, T, N, K, out_ldy, beta);
    else if (small)           dense_kquant_dp4a_prefill_kernel<13, 2><<<grid, block, 0, cs>>>(wb, x_q8, x_sc, x_sum, Y, T, N, K, out_ldy, beta);
    else if (ggml_type == 8)  dense_kquant_dp4a_prefill_kernel<8> <<<grid, block, 0, cs>>>(wb, x_q8, x_sc, x_sum, Y, T, N, K, out_ldy, beta);
    else if (ggml_type == 12) dense_kquant_dp4a_prefill_kernel<12><<<grid, block, 0, cs>>>(wb, x_q8, x_sc, x_sum, Y, T, N, K, out_ldy, beta);
    else if (ggml_type == 13) dense_kquant_dp4a_prefill_kernel<13><<<grid, block, 0, cs>>>(wb, x_q8, x_sc, x_sum, Y, T, N, K, out_ldy, beta);
    else                      dense_kquant_dp4a_prefill_kernel<14><<<grid, block, 0, cs>>>(wb, x_q8, x_sc, x_sum, Y, T, N, K, out_ldy, beta);
    if (cudaGetLastError() != cudaSuccess) return false;
    static std::atomic<bool> logged[16] = {};
    if (!logged[dev].load(std::memory_order_relaxed) && !logged[dev].exchange(true)) {
        std::fprintf(stderr, "strata prefill: dense dp4a ON for CUDA%d (sm_%d), type %d T=%lld N=%lld K=%lld tile=%ux%u%s; "
                     "STRATA_PREFILL_DENSE_DP4A=0 turns it off\n", dev, cc, ggml_type, (long long) T, (long long) N, (long long) K,
                     rows, tile, paired ? " paired" : "");
    }
    return true;
}

}  // namespace strata::prefill::dense_dp4a
#endif
