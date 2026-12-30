#pragma once

// Scalar launch arguments shared by the host and the Ascend C kernel.
namespace strata_cann {
constexpr unsigned tile = 2048;
enum Op : unsigned { scale, add, silu, rms, weighted_rms, l2 };
}  // namespace strata_cann
