# Ascend 310P kernels and token decoder (experimental)

`STRATA_ENABLE_CANN=ON` builds the `strata_kernels_cann` library and a standalone parity test.
Add `STRATA_CANN_DECODE=ON` to build the Qwen3.8-Flash-Next Q2_0 decoder. The port targets the
310P AI Core (`dav-m200`, `NPU_ARCH=2002`). It is a separate build from the app and server.

## Build and test

Use Linux, CMake 3.24 or newer and the CANN 8.3.RC1 toolkit. From the repository root, source the
toolkit's `set_env.sh` and choose a separate build directory for each mode. For example:

```sh
source /usr/local/Ascend/ascend-toolkit/set_env.sh
mode=cpu
soc=Ascend310P1
build="$HOME/strata-build/$soc-$mode"
cmake -S engine -B "$build" -DSTRATA_ENABLE_CANN=ON -DSTRATA_CANN_MODE="$mode" -DSOC_VERSION="$soc"
cmake --build "$build" --parallel 1
ctest --test-dir "$build" -V -j 1
```

| Mode | What the test runs |
| --- | --- |
| `cpu` | CANN's `tikicpulib` CPU twin of the Ascend C source. Needs writable space in `/tmp` for shared buffers. |
| `sim` | The compiled AI Core kernel through CANN's simulator. Use `Ascend310P1` with the 8.3.RC1 simulator. |
| `npu` (default) | The compiled kernel on ACL device 0. Set `soc` to the actual chip, e.g. `Ascend310P3`. Run CTest only on the NPU host. |

For `sim`, prepend `$ASCEND_HOME_PATH/tools/simulator/$soc/lib` to `LD_LIBRARY_PATH` in the build
shell. On a driverless x86-64 host, if `libascend_hal.so` is missing, append the toolkit's
`devlib/linux/x86_64` directory **after** the real CANN libraries for offline linking and simulation
only. Use the real driver on hardware. For a library-only build, set `-DSTRATA_BUILD_TESTS=OFF`.

CTest runs `fp32`, `rows`, `projection`, `gdn`, `quant`, `gemv`, `attention`, `router`, `kv`,
`indexer`, `topk`, `shared`, `gr`, `scaled`, `greedy` and `hits` separately. The decoder adds
`runtime`, `decode` and `cache`. To run just the indexer and selection tests:

```sh
ctest --test-dir "$build" -V -R '_(indexer|topk)$'
```

Each group has its own directory for the simulator's traces. Allow time for the two full
GDN steps. A simulator timeout gives no result for the remaining comparisons.

## Token decoder

Configure with `-DSTRATA_CANN_DECODE=ON` in addition to the options above. The
[C++ API](../engine/include/strata/core/cann_decode.hpp) and `strata-cann-decode` use token IDs.
For example, on a device host with an `npu` build and a prepared pack:

```sh
"$build/src/kernels/cann/strata-cann-decode" /path/to/pack --device 0 --context 2048 \
    --slots 2 --max-new 8 123 456
```

The last two numbers are example prompt IDs. The program prints one generated ID per line.
`--eos ID` stops after printing that ID. The prompt is processed one token at a time. The
prompt length plus `--max-new` minus one must fit `--context` (1–32,768). There is no tokenizer,
batched prefill or speculative decoding here. Sampling is greedy without penalties or logit bias.

* Use the standard planar pack (`index.txt`, `dense.bin`, `embd.bin`, `experts.bin`) from
  [strata_pack.py](../terminal/tools/strata_pack.py) and [pack_index.py](../terminal/tools/pack_index.py).
  The decoder expects the compiled 48-layer geometry, BF16 GR and indexer projections, an affine
  embedding and a Q8_K-activation output head. Native expert packs and re-quantized GR are unsupported.
* Dense weights, GDN history and state, FP16 paged KV, a contiguous indexer pool and work buffers
  stay on device. `--slots N` loads the first N of each layer's ten routes into reusable device slots
  each step (default 10). The host computes the other routes synchronously from the same Q8 bytes and
  FP32 scales. By default each step reads 48 × 10 blobs of 1,382,400 bytes from `experts.bin`
  (663,552,000 bytes). Lowering `--slots` reduces uploads, not file reads.
* Each decoder owns its context and stream. Use one caller at a time per decoder. `step(id, false)`
  advances the prompt without running the output head. Call `reset()` before reusing an interrupted
  sequence. Cancellation is checked between layers; it cannot interrupt an in-flight device kernel.
* `cpu` and `sim` are for reduced tests. Both reject a total device budget above `UINT32_MAX`
  bytes. The 8.3.RC1 Ascend310P1 simulator returned inconsistent memory counters and could hang
  on final context destruction after recording events. The simulator waits on the session stream
  instead. Only `npu` checks free device memory and uses events for host handoffs.
* The [decoder test](../engine/tests/core/cann_decode_test.cpp) builds a small synthetic pack and
  checks five GDN and QSA steps against a scalar reference. It crosses a page and an index block,
  alternates two sessions, and checks recovery after an interrupted step. It does not establish
  full-pack compatibility, generation quality or throughput on hardware.

### Optional decode optimizations

Use separate build directories for the baseline and `-DSTRATA_CANN_TILED_GEMV=ON`. The latter
processes multiple rows per transfer for the 2,560-wide projections, the 320-wide BF16 GR Up
and short quantized rows including the 640-wide expert Down. It reduces eight outputs together
in vector memory. The decoder also skips unused activation images and the indexer query when
all cells fit. Index keys are still updated. The default is off. Run `projection`, `gemv`, `gr`,
`hits`, `decode` and `cache` on both builds before comparing speed.

`--cache-per-layer N` keeps up to N experts per layer on the device across tokens. Leave it at
zero to stream weights. Otherwise use `1 <= --slots <= N <= 512`. Each layer protects all current
hits, then replaces its least recently used slots. Ranks assigned to the CPU still read the file.
`reset()` invalidates the cache and clears its counters. The cache replaces the streaming arena
and uses `48 × N × 1,382,400` device bytes. For example, N=64 needs about 3.96 GiB for experts
alone. Allow room for dense weights, state, KV and scratch too.

On a 310P with enough memory and the standard pack, use the same prompt IDs in every run:

```sh
"$build/src/kernels/cann/strata-cann-decode" /path/to/pack --device 0 --context 2048 \
    --slots 10 --cache-per-layer 64 --stats --max-new 129 123 456
```

`--stats` reports wall time from just after printing the first generated ID through printing the
last. A 129-token run measures 128 decode steps. `cache_hits`, `uploaded_experts` and `upload_bytes`
cover only device expert weights during those steps. Keep stdout on a local file for comparisons.
Check the generated IDs first. Compare streaming and caching on the same build, then compare
the two GEMV builds at the same cache size. Warm up and repeat in ABBA order. The target of
10 tokens/s requires 128 timed steps in at most 12.8 seconds. No 310P throughput is established yet.

With tiled GEMV enabled on CANN 8.3.RC1, the CPU twin passed `projection`, `gemv`, `gr`,
`hits`, `runtime`, `decode` and `cache`. The five-step cache fixture uses two layers, two device
routes and three slots per layer. It checked 7 uploads and 13 hits, including a change of routes
and the first scored selection at step five. The Ascend310P1 simulator passed `projection` and
`gemv` with the same optimization. These are focused checks on synthetic data.

## Operator contracts

The [launchers](../engine/src/kernels/cann/launch.cpp) implement existing `strata::kernels` entry
points. Pass contiguous device buffers. Supplying an ACL stream queues work asynchronously;
passing `nullptr` waits for the device. The CPU twin uses `AscendC::GmAlloc` buffers and runs synchronously.

### FP32 and gated delta net

* [`add_inplace`, `scale_inplace`, `silu_inplace`](../engine/include/strata/kernels/elementwise.hpp)
  operate on a flat vector. SiLU uses FP32 vector math, not a double-precision exponential.
* `rms_norm_weighted` divides each row by `sqrt(mean(x²) + eps)` and multiplies by `w` if supplied.
* [`gdn_l2_norm`](../engine/include/strata/kernels/gdn.hpp) uses `sqrt(sum(x²) + eps)` without weights.
  The caller applies query scaling separately.
* `gdn_conv_step` takes four taps. History is `[channels, 3]`, oldest first, and the weights are
  `[channels, 4]`. It updates history and writes the raw convolution. Apply SiLU separately.
* `gdn_gate` broadcasts `dt` and `ssm_a` over tokens and returns `softplus(alpha + dt) * ssm_a`.
  `gdn_beta_gate` applies sigmoid in place. Pass these results directly to `gdn_step`.
* `gdn_step` updates `[S, h_v, S]` state in place. It decays the old state, applies the delta and
  reads the updated state with the prescaled query. `S` is at most 128. `S` and `h_v` are multiples
  of eight, `h_v` is divisible by `h_k`, and `(h_v - 1) * S / 8` must fit a 16-bit DMA stride.
  Value head `h` uses query/key head `h % h_k` in the default build.
* `gdn_out_norm` applies per-head RMS normalization, a shared weight vector and `sigmoid(z)`.

Lengths (row widths for norms and gate, channels for convolution) must be multiples of eight floats
for 32-byte DMA. RMS and L2 norms accept up to 8,192 columns. `gdn_gate` and `gdn_out_norm`
accept up to 2,048.

### Conversions, projections and packed rows

* `f32_to_f16_bulk` and `f32_to_bf16_bulk` write 16-bit encodings with round-to-nearest-even.
  The element count must be a multiple of 16.
* [`bf16_gemv`, `bf16_gemv_split`, `bf16_gemv_pair`](../engine/include/strata/kernels/bf16_gemv.hpp)
  expand BF16 activation and weight bits to FP32 for vector reduction. The input width is a multiple
  of 16 up to 16,384. Each output count is a multiple of eight, except that the last nonempty
  matrix can have 1–7 rows. The pair shares one activation; either matrix may have zero rows.
  The split entry accepts a power-of-two thread count but uses
  the same AI Core reduction. These are the BF16-activation entry points, not CUDA FP32 MMVF.
* [`gr_read` and `gr_write`](../engine/include/strata/kernels/gr.hpp) use a caller-owned workspace
  sized by `gr_workspace_bytes` and bound by `gr_workspace_init`. The read normalizes each stream
  separately, rounds the projection inputs to BF16 and mixes the gated FP32 streams. A null Inject
  matrix leaves the Inject output untouched. The residual write can update the input in place.
* `embedding_gather` decodes an already selected row of low-bit-first 2-, 4- or 8-bit codes.
  Each group has a scale and an optional offset. Group sizes are multiples of 16 up to 2,048.
  The row must contain whole groups. [`dequant_s2`](../engine/include/strata/kernels/dequant_s2.hpp)
  decodes 64-element groups with a bias of -1 and waits for completion.
* [`moe_combine`](../engine/include/strata/kernels/shared_expert.hpp) sums up to 64 weighted rows
  in FP32 and adds the optional shared output without weighting it. Row widths are multiples of eight.
* [`rope_neox_apply`](../engine/include/strata/kernels/rope.hpp) uses a host-built cosine/sine table
  and one device position per row. The caller must supply valid table indices. The head width is a
  multiple of eight up to 2,048 and the rotated prefix a multiple of 16. In-place rotation is supported.
  The table builder supports unscaled, linear and YaRN scaling. This path uses text positions.

### Quantized projections and experts

* [`quantize_q8_0` and `quantize_q8_K`](../engine/include/strata/kernels/quantize_act.hpp) write
  34 bytes per 32 values and 292 bytes per 256 values, respectively. Q8_0 rounds using the FP32
  scale and stores an FP16 scale. Q8_K uses the first signed maximum by magnitude, a FP32 scale
  and sixteen signed sums. `dequant_q8_0` and `dequant_q8_K` use the stored scales.
* `quantize_act_images` can write either or both Q8 images and BF16. Pass `nullptr` to skip an
  image. The input length must be a multiple of 256 even for BF16 alone. `swilu_quantize_q8_0`
  and `swilu_quantize_q8_K` write `silu(gate) * up` and quantize those same FP32 values. The
  product may overwrite `gate`. Kinds 0 and 1 both use AI Core FP32 SiLU.
* [`s_gemv_q8_0_split`, `s_gemv_q8k` and `s_gemv_q8k_split`](../engine/include/strata/kernels/s_gemv.hpp)
  accept 2-, 4- and 8-bit affine forms and 4-bit IQ4NL. `s2_gemv_q8` uses 2-bit codes, bias -1 and
  64 values per group. Input widths up to 8,192 must fill whole activation blocks, whole scale
  groups and 32-byte chunks of packed codes. Each group has a power-of-two size of at least 16.
  Pass FP32 scales and an offset plane only if the form calls for one. Row counts are multiples of eight.
* [`router_top10`](../engine/include/strata/kernels/router_top10.hpp) takes up to 2,048 experts
  in multiples of eight and selects 1 to 64. It normalizes across all experts, prefers smaller
  IDs on tied probabilities, then renormalizes the selected weights with a `2^-14` floor.
* [`shared_expert`](../engine/include/strata/kernels/shared_expert.hpp) uses each canonical form's
  `act_kind` to select Q8_0 or Q8_K independently for gate, up and down. It multiplies the down
  projection by `sigmoid(dot(x_bf16, gate_inp_bf16))`. Allocate `shared_expert_scratch_bytes(n_ff)`
  on the device before calling it. The 640-wide down projection uses Q8_0.
* `quantize_q8_0_scaled` and `swilu_quantize_q8_0_scaled` also write one FP32 scale per block.
  They multiply by the FP32 reciprocal and round halves away from zero. Ordinary Q8_0 rounds
  to nearest even. Both keep the FP16 block header.
* [`moe_hit_select`, `moe_hit_grouped_s2_dev` and `moe_hit_add`](../engine/include/strata/kernels/s2_expert_grouped.hpp)
  preserve the original route ranks. Supply a valid slot table, `cap` output rows, and scratch sized
  by `moe_hit_grouped_scratch_bytes`. The static-count variant takes a hit count, not the number of
  destination rows. The blob holds interleaved Gate/Up codes, Down codes and FP16 scale planes.
  Optional FP32 activation scales replace the Q8 headers for both projections. Add hits to zeroed
  rows beside the host results, then call `moe_combine` once to apply routing weights.

### QSA decode

The [QSA API](../engine/include/strata/kernels/qsa.hpp) has direct calls and calls that read the
current token's counts from device memory. Use `qsa_step_fill` on the host and upload the four
`int32_t` entries together. The caller owns the table bounds and must keep the step, capacities
and buffers consistent. Supplying the same capacity on every step does not fix the selection width.

* `kv_append`, `kv_append_step`, `kv_append_steps` and `kv_append_fp16_indirect` write FP16 keys
  and values through a device page table. The batch calls use element strides and require distinct
  destination cells. Indirect batches read a `QsaAttnPools` descriptor per token. An empty
  `KvHostPools` is valid. Host streaming and compressed KV pools are not supported. Negative page
  entries are skipped; make all selected pages resident before `kv_gather` or `kv_gather_step`.
* `indexer_key_append` stores the raw tail and pools each complete block. It applies weighted RMS
  and rotates the mean at `pos_base + first_cell`. The spare key comes from cell zero and table
  row zero. It moves to the next free row after each completion. Use a contiguous FP32 pool,
  2 to 32 cells per block, 1 to 32 query heads and a width divisible by eight up to 256. The
  rotated prefix is a positive multiple of 16 no larger than the width.
* `qsa_index` and `qsa_index_step` sum positive per-head dot products, add an optional block bias
  and give incomplete tail cells a finite `1e9` bonus. `topk_512` and `topk_512_step` select up
  to `idx_top_k + idx_block - 1` cells and return ascending IDs. Equal scores favor lower IDs,
  signed zeros tie and NaNs rank last. The indexer and selection support up to 32,768 cells.
  For the step API allocate at least `qsa_selection_width(kTopkMaxCells, s)` IDs.
* `qsa_attend` and `qsa_attend_step` use gathered FP16 rows, up to 8,192 selected cells, and
  FP32 softmax. Query head `h` uses KV head `h / (n_head / n_head_kv)`. Use a head width of
  64, 128, 192 or 256. An empty selection gives zero output. `qsa_gate_apply` and
  `qsa_gate_apply_f32` multiply by the sigmoid of the second half of each query head and write
  FP16 and FP32 respectively.

### Limits of the tests

Keep inputs and results disjoint except for documented in-place calls. Element counts and packed
Q8 byte counts must fit `uint32_t`. These kernels use FP32 vector math. Rounding can differ from
CUDA's double-precision calculations, including at a selection boundary.

The [parity test](../engine/tests/kernels/cann_parity.cpp) checks multi-core tiling, a short final tile,
zero and near-zero rows, optional weights, guards and invalid shapes. It also checks two successive
convolution and recurrence steps, conversion and quantization bits, projections, packed rows,
shared expert results, stable routing, pooled keys, selected IDs, permuted pages and attention.
It compares the entire recurrent state as well as the output. CPU and simulator passes do not
establish device speed, model quality or end-to-end inference support.
