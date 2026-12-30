#pragma once

#include "strata/kernels/cpu/expert.hpp"

namespace strata::kernels {

// Standard planar S2, also used by the reduced decoder parity fixture.
struct CannS2 {
    int width, ff;
    constexpr size_t plane() const { return size_t(width) * ff; }
    constexpr size_t down_codes() const { return 2 * plane() / 4; }
    constexpr size_t gu_scales() const { return 3 * plane() / 4; }
    constexpr size_t down_scales() const { return gu_scales() + 2 * plane() / cpu::QK * 2; }
    constexpr size_t bytes() const { return 3 * plane() / cpu::QK * cpu::BB; }
    void grouped(const uint8_t* base, const int32_t* slot, const int32_t* dst, const int32_t* count,
                 int64_t capacity, int64_t stride, const uint8_t* x, void* scratch, float* out, void* stream,
                 const float* scales) const;
};

inline constexpr CannS2 cann_s2{cpu::H, cpu::FF};
static_assert(cann_s2.down_codes() == cpu::O_D_CODES && cann_s2.gu_scales() == cpu::O_GU_SCALES &&
              cann_s2.down_scales() == cpu::O_D_SCALES && cann_s2.bytes() == cpu::BLOB);

}  // namespace strata::kernels
