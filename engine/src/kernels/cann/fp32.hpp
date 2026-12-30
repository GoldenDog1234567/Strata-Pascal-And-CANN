#pragma once

// Scalar launch arguments shared by the host and the Ascend C kernel.
namespace strata_cann {
constexpr unsigned tile = 2048;
constexpr unsigned max_width = 8192;
constexpr unsigned conv_tile = 256;
constexpr unsigned combine_tile = 512;
constexpr int index_cells = 32768;
constexpr unsigned q80_bytes = 34, q8k_bytes = 292;
enum Image : unsigned { q80 = 1, q8k = 2, bf = 4, swilu = 8, scaled = 16, interleaved = 32 };
enum Matrix : unsigned { use_k = 1, use_offset = 2, use_lut = 4 };
enum Op : unsigned { scale, add, silu, rms, weighted_rms, l2, beta_gate, decay_gate, out_norm, stream_rms };
}  // namespace strata_cann
