#include "convert.hpp"
#include "strata/kernels/f16_bits.hpp"

using namespace AscendC;
using namespace strata_cann;

// Q8_0 divides in double before rounding to the nearest even integer. A
// correctly rounded FP32 quotient can differ only if it lands on a half.
// Resolve those lanes exactly with the two 24-bit significands (no FP64 on m200).
__aicore__ inline int32_t round_half(uint32_t x, uint32_t scale) {
    uint32_t ex = (x >> 23) & 255, es = scale >> 23;
    uint32_t mx = (x & 0x7fffff) | (ex ? 0x800000 : 0);
    uint32_t ms = (scale & 0x7fffff) | (es ? 0x800000 : 0);
    // |x|/scale is between 0.5 and 127. The shifts are at most seven bits.
    int shift = int(ex ? ex : 1) - int(es ? es : 1);
    if (shift > 0) mx <<= shift;
    else ms <<= -shift;
    uint32_t q = mx / ms;
    const uint32_t twice = 2 * (mx - q * ms);
    if (twice > ms || (twice == ms && (q & 1))) ++q;
    return x >> 31 ? -int32_t(q) : int32_t(q);
}

// Below 2^-119 the Q8_0 scale may be subnormal. Express all magnitudes
// in units of 2^-149 to avoid a flushed divisor and clamp before int8 cast.
__aicore__ inline uint32_t tiny_units(uint32_t bits) {
    const uint32_t exponent = (bits >> 23) & 255, fraction = bits & 0x7fffff;
    return exponent ? (fraction | 0x800000u) << (exponent - 1) : fraction;
}

__aicore__ inline void tiny_q80(const LocalTensor<uint32_t>& bits, const LocalTensor<int32_t>& ints) {
    uint32_t maximum = 0;
    for (uint32_t i = 0; i < 32; ++i) {
        const uint32_t a = tiny_units(bits.GetValue(i));
        if (a > maximum) maximum = a;
    }
    const uint32_t scale = (maximum + 63) / 127;
    for (uint32_t i = 0; i < 32; ++i) {
        const uint32_t word = bits.GetValue(i), a = tiny_units(word);
        uint32_t q = scale ? a / scale : (a ? 128 : 0);
        const uint32_t twice = 2 * (a - q * scale);
        if (scale && (twice > scale || (twice == scale && (q & 1)))) ++q;
        const uint32_t limit = word >> 31 ? 128 : 127;
        if (q > limit) q = limit;
        ints.SetValue(i, word >> 31 ? -int32_t(q) : int32_t(q));
    }
    fence<HardEvent::S_V>();
}

// Expert activations use FP32 reciprocal multiplication and signed half-away
// rounding. Keep the multiply and the addition separate, including near ties.
__aicore__ inline void expert_levels(const LocalTensor<float>& x, const LocalTensor<float>& tmp,
                                     const LocalTensor<float>& d, const LocalTensor<int32_t>& ints,
                                     uint32_t magnitude) {
    auto values = tmp[256];
    auto denom = tmp[64];
    if (magnitude < 0x04000000) {
        // Work in units of 2^-149 so FTZ cannot discard a small scale.
        auto raw = x.ReinterpretCast<uint32_t>();
        uint32_t maximum = 0;
        for (uint32_t i = 0; i < 32; ++i) {
            const uint32_t word = raw.GetValue(i), a = tiny_units(word);
            if (a > maximum) maximum = a;
            ints.SetValue(i, word >> 31 ? -int32_t(a) : int32_t(a));
        }
        const uint32_t units = (maximum + 63) / 127;
        d.ReinterpretCast<uint32_t>().SetValue(0, units);
        fence<HardEvent::S_V>();
        Cast(values, ints, RoundMode::CAST_NONE, 32);
        if (!units) { Duplicate(ints, 0, 32); return; }
        if (units <= (1u << 21)) { // 1/d overflows: saturate nonzero lanes.
            Mins(ints, ints, 1, 32);
            Maxs(ints, ints, -1, 32);
            Muls(ints, ints, 127, 32);
            return;
        }
        Duplicate(ints, int32_t(units), 8);
        Cast(denom, ints, RoundMode::CAST_NONE, 8);
    } else {
        Duplicate(tmp, 127.f, 8);
        Div(d, tmp[768], tmp, 1);
        DataCopy(denom, d, 8);
        DataCopy(values, x, 32);
    }
    Duplicate(tmp, 1.f, 8);
    Div(denom, tmp, denom, 1);
    fence<HardEvent::V_S>();
    Muls(values, values, denom.GetValue(0), 32);
    mask_bits(ints, values.ReinterpretCast<int32_t>(), int32_t(0x80000000u), 32);
    Adds(ints, ints, 0x3f000000, 32);
    Add(values, values, ints.ReinterpretCast<float>(), 32);
    Cast(ints, values, RoundMode::CAST_TRUNC, 32);
    Maxs(ints, ints, -127, 32);
    Mins(ints, ints, 127, 32);
}

__aicore__ inline void quant_block(const LocalTensor<float>& x, const LocalTensor<float>& tmp,
                                   TQue<TPosition::VECOUT, 1>& output, const GlobalTensor<uint8_t>& dst,
                                   bool k, bool expert = false, uint32_t lane = 0) {
    const uint32_t n = k ? 256 : 32;
    auto values = tmp[256];
    auto ints = tmp[512].ReinterpretCast<int32_t>();
    auto peak = tmp[768];
    auto d = peak[8];
    auto out = output.AllocTensor<uint8_t>();
    Duplicate(out.ReinterpretCast<uint16_t>(), uint16_t(0), 16);
    Abs(tmp, x, n);
    ReduceMax(peak, tmp, values, n, k);
    fence<HardEvent::V_S>();
    const uint32_t magnitude = peak.ReinterpretCast<uint32_t>().GetValue(0);
    if (k && magnitude == 0) {
        Duplicate(out[32].ReinterpretCast<uint16_t>(), uint16_t(0), 144);
    } else {
        if (k) {
            // Use the signed first maximum, including when magnitudes tie.
            const uint32_t index = peak.ReinterpretCast<uint32_t>().GetValue(1);
            Duplicate(tmp, x.GetValue(index), 8);
            Duplicate(d, -127.0f, 8);
            Div(d, d, tmp, 8);
            fence<HardEvent::V_S>();
            Muls(values, x, d.GetValue(0), n);
            Duplicate(tmp, 1.0f, 8);
            Div(out.ReinterpretCast<float>(), tmp, d, 8);
            Cast(ints, values, RoundMode::CAST_RINT, n);
        } else if (expert) {
            expert_levels(x, tmp, d, ints, magnitude);
            fence<HardEvent::V_S>();
            const float scale = d.GetValue(0);
            tmp.SetValue(784 + lane, scale);
            out.ReinterpretCast<uint16_t>().SetValue(0, strata::kernels::f16_from_f32(scale));
            fence<HardEvent::S_V>();
        } else if (magnitude < 0x04000000) {
            tiny_q80(x.ReinterpretCast<uint32_t>(), ints);
        } else {
            Duplicate(tmp, 127.0f, 8);
            Div(d, peak, tmp, 1);
            fence<HardEvent::V_S>();
            const float scale = d.GetValue(0);
            out.ReinterpretCast<uint16_t>().SetValue(0, strata::kernels::f16_from_f32(scale));
            fence<HardEvent::S_V>();
            Duplicate(tmp, scale, n);
            Div(values, x, tmp, n);
            Cast(ints, values, RoundMode::CAST_RINT, n);
            Cast(tmp, ints, RoundMode::CAST_NONE, n);
            Sub(tmp, values, tmp, n);
            Abs(tmp, tmp, n);
            ReduceMax(peak, tmp, values, n);
            fence<HardEvent::V_S>();
            if (peak.ReinterpretCast<uint32_t>().GetValue(0) == 0x3f000000) {
                const uint32_t bits = d.ReinterpretCast<uint32_t>().GetValue(0);
                for (uint32_t i = 0; i < 32; ++i) {
                    if (tmp.ReinterpretCast<uint32_t>().GetValue(i) == 0x3f000000)
                        ints.SetValue(i, round_half(x.ReinterpretCast<uint32_t>().GetValue(i), bits));
                }
                fence<HardEvent::S_V>();
            }
        }
        Cast(values, ints, RoundMode::CAST_NONE, n);
        auto halves = tmp.ReinterpretCast<half>();
        Cast(halves, values, RoundMode::CAST_NONE, n);
        Cast(out[32].ReinterpretCast<int8_t>(), halves, RoundMode::CAST_TRUNC, n);
        if (k) {
            // Each signed 16-byte sum is exact in FP32 and fits int16_t.
            BlockReduceSum(tmp, values, 4, 64, 1, 1, 8);
            PairReduceSum(values, tmp, 1, 32, 1, 1, 8);
            Cast(ints, values, RoundMode::CAST_RINT, 16);
            Cast(out[288].ReinterpretCast<int16_t>(), ints, RoundMode::CAST_NONE, 16);
        }
    }
    output.EnQue(out);
    auto result = output.DeQue<uint8_t>();
    // m200 DMA needs a whole 32-byte block in UB but only element alignment
    // in GM. Overwrite the padding *inside* this block, never the next scale.
    DataCopy(dst, result, 32);
    PipeBarrier<PIPE_MTE3>();
    DataCopy(dst[k ? 4 : 2], result[32], k ? 288 : 32);
    output.FreeTensor(result);
}

extern "C" __global__ __aicore__ void strata_quant(GM_ADDR data, GM_ADDR blocks, GM_ADDR superblocks,
                                                  GM_ADDR rounded, GM_ADDR up, GM_ADDR products,
                                                  GM_ADDR scales, GM_ADDR hits, uint32_t n, uint32_t images,
                                                  uint32_t per_hit) {
    TPipe pipe;
    TQue<TPosition::VECIN, 1> input;
    TQue<TPosition::VECOUT, 1> output;
    TBuf<TPosition::VECCALC> scratch;
    const bool fused = images & swilu;
    if (per_hit) {
        const int32_t count = buffer<int32_t>(hits, 1).GetValue(0);
        if (count <= 0 || uint32_t(count) > n / per_hit) return;
        n = count * per_hit;
    }
    pipe.InitBuffer(input, 1, (fused ? 512 : 256) * sizeof(float));
    pipe.InitBuffer(output, 1, fused ? 1024 : 512);
    pipe.InitBuffer(scratch, 800 * sizeof(float));
    auto x = buffer(data, images & interleaved ? 2 * n : n);
    auto small = buffer<uint8_t>(blocks, n / 32 * q80_bytes);
    auto large = buffer<uint8_t>(superblocks, n / 256 * q8k_bytes);
    auto bits = buffer<uint16_t>(rounded, n);
    const uint32_t step = images & (bf | q8k) ? 256 : 32;
    // A scaled tile owns 8..15 adjacent scales (or the entire short row).
    // This keeps scalar cache writes disjoint from other cores' DMA.
    const uint32_t tiles = images & scaled ? (n < 256 ? 1 : n / 256) : n / step;
    for (uint32_t t = GetBlockIdx(); t < tiles; t += GetBlockNum()) {
        const uint32_t start = t * (images & scaled ? 256 : step);
        const uint32_t end = t + 1 == tiles ? n : start + (images & scaled ? 256 : step);
        for (uint32_t i = start; i < end; i += step) {
            auto src = input.AllocTensor<float>();
            if (images & interleaved) DataCopy(src, x[2 * i], 2 * step);
            else {
                DataCopy(src, x[i], step);
                if (fused) DataCopy(src[step], buffer(up, n)[i], step);
            }
            input.EnQue(src);
            auto in = input.DeQue<float>();
            auto tmp = scratch.Get<float>();
            if (images & interleaved) {
                uint64_t kept = 0;
                GatherMask(tmp, in, 1, true, 64, GatherMaskParams{1, 1, 8, 0}, kept);
                GatherMask(tmp[32], in, 2, true, 64, GatherMaskParams{1, 1, 8, 0}, kept);
                Silu(in, tmp, 32);
                Mul(in, in, tmp[32], 32);
            } else if (fused) {
                // Quantize the same FP32 products that we expose to the caller.
                Silu(tmp, in, step);
                Mul(in, tmp, in[step], step);
                auto out = output.AllocTensor<float>();
                DataCopy(out, in, step);
                output.EnQue(out);
                auto result = output.DeQue<float>();
                DataCopy(buffer(products, n)[i], result, step);
                output.FreeTensor(result);
            }
            if (images & q80) {
                for (uint32_t j = 0; j < step; j += 32)
                    quant_block(in[j], tmp, output, small[(i + j) / 32 * q80_bytes], false,
                                images & scaled, (i - start) / 32);
            }
            if (images & q8k) quant_block(in, tmp, output, large[i / 256 * q8k_bytes], true);
            if (images & bf) {
                auto out = output.AllocTensor<uint16_t>();
                convert(out, in, tmp.ReinterpretCast<int32_t>(), step, true);
                output.EnQue(out);
                auto result = output.DeQue<uint16_t>();
                DataCopy(bits[i], result, step);
                output.FreeTensor(result);
            }
            input.FreeTensor(in);
        }
        if (images & scaled)
            store_row(output, buffer(scales, n / 32)[start / 32], scratch.Get<float>()[784], (end - start) / 32);
    }
}

__aicore__ inline void unpack_q8(TQue<TPosition::VECIN, 1>& queue, const GlobalTensor<uint8_t>& packed,
                                 const LocalTensor<float>& dst, const LocalTensor<half>& tmp, bool k,
                                 bool expert = false, float multiplier = 0.f) {
    const uint32_t n = k ? 256 : 32;
    auto raw = queue.AllocTensor<uint8_t>();
    DataCopy(raw, packed, 32);
    DataCopy(raw[32], packed[k ? 4 : 2], n);
    queue.EnQue(raw);
    auto in = queue.DeQue<uint8_t>();
    Cast(tmp, in[32].ReinterpretCast<int8_t>(), RoundMode::CAST_NONE, n);
    Cast(dst, tmp, RoundMode::CAST_NONE, n);
    fence<HardEvent::V_S>();
    const float scale = expert ? multiplier : k ? in.ReinterpretCast<float>().GetValue(0)
                          : strata::kernels::f32_from_f16(in.ReinterpretCast<uint16_t>().GetValue(0));
    Muls(dst, dst, scale, n);
    queue.FreeTensor(in);
}

extern "C" __global__ __aicore__ void strata_dequant(GM_ADDR blocks, GM_ADDR data, uint32_t n, uint32_t k) {
    TPipe pipe;
    TQue<TPosition::VECIN, 1> input;
    TQue<TPosition::VECOUT, 1> output;
    TBuf<TPosition::VECCALC> scratch;
    const uint32_t step = k ? 256 : 32;
    const uint32_t bytes = k ? q8k_bytes : q80_bytes;
    pipe.InitBuffer(input, 1, step + 32);
    pipe.InitBuffer(output, 1, step * sizeof(float));
    pipe.InitBuffer(scratch, step * sizeof(half));
    auto packed = buffer<uint8_t>(blocks, n / step * bytes);
    auto y = buffer(data, n);
    for (uint32_t i = GetBlockIdx(); i < n / step; i += GetBlockNum()) {
        auto out = output.AllocTensor<float>();
        unpack_q8(input, packed[i * bytes], out, scratch.Get<half>(), k);
        output.EnQue(out);
        auto result = output.DeQue<float>();
        DataCopy(y[i * step], result, step);
        output.FreeTensor(result);
    }
}

// Unpack one byte into four, two or one codes. The byte and scale maps use
// byte offsets into FP32-sized lanes. Only a single vector of masks and
// multipliers is needed: its source repeat stride is zero for all rows.
__aicore__ inline void code_pattern(const LocalTensor<int32_t>& mask, const LocalTensor<float>& factor,
                                    uint32_t bits) {
    const uint64_t every = bits == 2 ? 0x1111111111111111ull : 0x5555555555555555ull;
    for (uint32_t lane = 0; lane < 8 / bits; ++lane) {
        uint64_t lanes[2] = {every << lane, 0};
        const uint32_t shift = lane * bits;
        Duplicate(mask, int32_t(((1u << bits) - 1) << shift), lanes, 1, 1, 8);
        // 2^-shift is exact. Construct the FP32 exponent without a scalar divide.
        Duplicate(factor.ReinterpretCast<int32_t>(), int32_t((127 - shift) << 23), lanes, 1, 1, 8);
    }
}

// Both dense forms and routed experts stream eight rows per iteration.
// The latter read FP16 metadata in the slot and can use independent FP32
// activation scales. The slot pitch and offset arithmetic must be 64 bit.
template <bool Expert>
__aicore__ inline void project(GM_ADDR blocks, GM_ADDR codes, GM_ADDR scales, GM_ADDR offsets,
                               GM_ADDR dst, uint32_t width, uint32_t rows, uint32_t bits,
                               uint32_t group, float inv_group, float bias, uint32_t mode,
                               uint64_t table_lo, uint64_t table_hi, GM_ADDR slots, GM_ADDR indices,
                               GM_ADDR act_scale, uint32_t hits, uint64_t stride_bytes, bool down, bool fp32,
                               uint32_t dst_rows) {
    TPipe pipe;
    TQue<TPosition::VECIN, 1> input, metadata;
    TQue<TPosition::VECOUT, 1> output;
    TBuf<TPosition::VECCALC> scratch;
    const bool k = mode & use_k;
    const uint32_t step = k ? 256 : 32, stride = k ? q8k_bytes : q80_bytes;
    const uint32_t groups = width / group, per_byte = 8 / bits, bytes = width / per_byte;
    // Bound the expanded tile to 5120 floats. Gate/Up uses two rows per
    // transfer, Down eight. Each tile ends on a whole 32-byte partial block.
    uint32_t batch = 1;
#ifdef STRATA_CANN_TILED_GEMV
    if (width == 2560) batch = 2;
    else if (width <= 640 && width % 128 == 0) batch = 8;
#endif
    const uint32_t lanes = batch * width, packed_bytes = batch * bytes;
    const uint32_t pitch = (lanes + 63) / 64 * 64;
    // The m200 twin clips Gather to the source tensor length even when the
    // indices repeat. Reserve the expanded extent; DMA only the actual plane.
    const uint32_t span = mode & use_lut ? pitch : 0;
    const uint32_t plane = 8 * groups;
    pipe.InitBuffer(input, 1, packed_bytes > step + 32 ? packed_bytes : step + 32);
    pipe.InitBuffer(metadata, 1, ((mode & use_offset ? plane : 0) + pitch) * sizeof(float) +
                                 (Expert ? plane * sizeof(half) : 0));
    pipe.InitBuffer(output, 1, 32);
    const uint32_t partial_pitch = (width + 511) / 512 * 8;
    pipe.InitBuffer(scratch, (5 * pitch + 128 + span + (batch > 1 ? 24 * partial_pitch : 8)) * sizeof(float));
    auto offset = buffer(offsets, rows * groups);
    auto x = scratch.Get<float>();
    auto row = x[pitch];
    auto tmp = row[pitch];
    auto byte_map = tmp[pitch].ReinterpretCast<int32_t>();
    auto scale_map = byte_map[pitch];
    auto mask = scale_map[pitch];
    auto factor = mask[64].ReinterpretCast<float>();
    auto lut = factor[64];
    auto sum = lut[span];
    // For one scale per 64 weights, gather only eight copies and reuse the
    // same 32-byte block across the eight blocks of a vector instruction.
    const bool broadcast = batch > 1 && group == 64;
    const uint32_t scale_lanes = broadcast ? lanes / 8 : lanes;
    CreateVecIndex(tmp, 0.0f, scale_lanes);
    Muls(tmp, tmp, broadcast ? .125f : inv_group, scale_lanes);
    Cast(scale_map, tmp, RoundMode::CAST_FLOOR, scale_lanes);
    Muls(scale_map, scale_map, 4, scale_lanes);
#ifdef STRATA_CANN_TILED_GEMV
    auto pad_map = sum[batch > 1 ? 16 * partial_pitch : 0].ReinterpretCast<uint32_t>();
    if (batch > 1) reduction_map(pad_map, width / 64);
#endif
    if (bits != 8) {
        CreateVecIndex(row.ReinterpretCast<int32_t>(), 0, lanes);
        mask_bits(byte_map, row.ReinterpretCast<int32_t>(), -int32_t(per_byte), lanes);
        if (bits == 4) Muls(byte_map, byte_map, 2, lanes);
        code_pattern(mask, factor, bits);
    }
    if (mode & use_lut) {
        fence<HardEvent::V_S>();
        auto entries = tmp.ReinterpretCast<uint64_t>();
        entries.SetValue(0, table_lo);
        entries.SetValue(1, table_hi);
        fence<HardEvent::S_V>();
        Cast(row.ReinterpretCast<half>(), tmp.ReinterpretCast<int8_t>(), RoundMode::CAST_NONE, 16);
        Cast(lut, row.ReinterpretCast<half>(), RoundMode::CAST_NONE, 16);
    }
    for (uint32_t h = 0; h < hits; ++h) {
        const int32_t slot = Expert ? buffer<int32_t>(slots, hits).GetValue(h) : 0;
        const int32_t target = down ? buffer<int32_t>(indices, hits).GetValue(h) : int32_t(h);
        // Gate/up shares one input across all hits, even if slot 0 is absent.
        if (down && (slot < 0 || uint32_t(target) >= dst_rows)) continue;
        if (!h || down) {
            const uint32_t base = h * (width / step);
            auto act = buffer<uint8_t>(blocks + base * stride, width / step * stride);
            for (uint32_t j = 0; j < width; j += step) {
                const float d = fp32 ? buffer(act_scale, base + width / step).GetValue(base + j / step) : 0.f;
                unpack_q8(input, act[j / step * stride], x[j], row.ReinterpretCast<half>(), k, fp32, d);
            }
            for (uint32_t t = 1; t < batch; t *= 2) DataCopy(x[t * width], x, t * width);
        }
        if (slot < 0) continue;
        const uint64_t off = uint64_t(slot) * stride_bytes;
        auto packed = buffer<uint8_t>(codes + off, rows * bytes);
        auto scale = buffer(scales + off, rows * groups);
        auto y = buffer(dst + uint64_t(target) * rows * sizeof(float), rows);
        for (uint32_t r = GetBlockIdx() * 8; r < rows; r += GetBlockNum() * 8) {
            auto meta = metadata.AllocTensor<float>();
            if (Expert) {
                auto fp16 = buffer<half>(scales + off, rows * groups);
                DataCopy(meta[pitch].ReinterpretCast<half>(), fp16[r * groups], plane);
            } else DataCopy(meta, scale[r * groups], plane);
            if (mode & use_offset) DataCopy(meta[plane], offset[r * groups], plane);
            metadata.EnQue(meta);
            auto params = metadata.DeQue<float>();
            if (Expert) Cast(params, params[pitch].ReinterpretCast<half>(), RoundMode::CAST_NONE, plane);
            auto out = output.AllocTensor<float>();
            for (uint32_t i = 0; i < 8; i += batch) {
                auto raw = input.AllocTensor<uint8_t>();
                DataCopy(raw, packed[(r + i) * bytes], packed_bytes);
                input.EnQue(raw);
                auto data = input.DeQue<uint8_t>();
                auto halves = tmp.ReinterpretCast<half>();
                Cast(halves, data, RoundMode::CAST_NONE, packed_bytes);
                input.FreeTensor(data);
                if (bits == 8) {
                    Cast(row, halves, RoundMode::CAST_NONE, lanes);
                } else {
                    Cast(row.ReinterpretCast<int32_t>(), halves, RoundMode::CAST_RINT, packed_bytes);
                    Gather(tmp, row, byte_map.ReinterpretCast<uint32_t>(), 0, lanes);
                    auto words = tmp.ReinterpretCast<uint16_t>();
                    const BinaryRepeatParams repeat{1, 1, 1, 8, 8, 0};
                    And(words, words, mask.ReinterpretCast<uint16_t>(), 128, pitch / 64, repeat);
                    Cast(row, tmp.ReinterpretCast<int32_t>(), RoundMode::CAST_NONE, lanes);
                    Mul(row, row, factor, 64, pitch / 64, repeat);
                }
                if (mode & use_lut) {
                    Muls(row, row, 4.f, lanes);
                    Cast(tmp.ReinterpretCast<int32_t>(), row, RoundMode::CAST_RINT, lanes);
                    Gather(row, lut, tmp.ReinterpretCast<uint32_t>(), 0, lanes);
                } else {
                    Adds(row, row, bias, lanes);
                }
                // Keep the gather base aligned even for rows with fewer than
                // eight scales. The row start is part of each byte offset.
                if (i) Adds(scale_map, scale_map, int32_t(batch * groups * 4), scale_lanes);
                auto indices = scale_map.ReinterpretCast<uint32_t>();
                Gather(tmp, params, indices, 0, scale_lanes);
                const BinaryRepeatParams reuse{1, 1, 0, 8, 8, 1};
                if (broadcast) Mul(row, row, tmp, 64, lanes / 64, reuse);
                else Mul(row, row, tmp, lanes);
                if (mode & use_offset) {
                    Gather(tmp, params[plane], indices, 0, scale_lanes);
                    if (broadcast) Add(row, row, tmp, 64, lanes / 64, reuse);
                    else Add(row, row, tmp, lanes);
                }
                Mul(row, row, x, lanes);
#ifdef STRATA_CANN_TILED_GEMV
                if (batch > 1) {
                    WholeReduceSum(sum[i * (width / 64)], row, 64, lanes / 64, 1, 1, 8);
                    continue;
                }
#endif
                ReduceSum(sum, row, tmp, width);
                fence<HardEvent::V_S>();
                out.SetValue(i, sum.GetValue(0));
                fence<HardEvent::S_V>();
            }
            metadata.FreeTensor(params);
#ifdef STRATA_CANN_TILED_GEMV
            if (batch > 1) finish_dots(out, sum, pad_map, width / 64);
#endif
            if (batch < 8) Adds(scale_map, scale_map, -int32_t((8 - batch) * groups * 4), scale_lanes);
            output.EnQue(out);
            auto result = output.DeQue<float>();
            DataCopy(y[r], result, 8);
            output.FreeTensor(result);
        }
    }
}

extern "C" __global__ __aicore__ void strata_q8_gemv(GM_ADDR blocks, GM_ADDR codes, GM_ADDR scales, GM_ADDR offsets,
                                                    GM_ADDR dst, uint32_t width, uint32_t rows, uint32_t bits,
                                                    uint32_t group, float inv_group, float bias, uint32_t mode,
                                                    uint64_t table_lo, uint64_t table_hi) {
    project<false>(blocks, codes, scales, offsets, dst, width, rows, bits, group, inv_group, bias, mode,
                   table_lo, table_hi, blocks, blocks, blocks, 1, 0, false, false, 1);
}

extern "C" __global__ __aicore__ void strata_expert(GM_ADDR blocks, GM_ADDR multipliers, GM_ADDR codes,
                                                   GM_ADDR scales, GM_ADDR slots, GM_ADDR indices, GM_ADDR count,
                                                   GM_ADDR dst, uint32_t width, uint32_t rows, uint32_t cap,
                                                   uint64_t stride, uint32_t dynamic, uint32_t down, uint32_t fp32) {
    const uint32_t hits = dynamic ? buffer<uint32_t>(count, 1).GetValue(0) : cap;
    if (!hits || hits > cap) return;
    // For a static list cap counts hits, not routed rows (a single hit may
    // target rank 9). The dynamic API uses the route capacity for both.
    project<true>(blocks, codes, scales, scales, dst, width, rows, 2, 64, 1.f / 64, -1.f, 0,
                  0, 0, slots, indices, multipliers, hits, stride, down, fp32, dynamic ? cap : 64);
}
