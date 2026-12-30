# Ascend 310P kernels (experimental)

`STRATA_ENABLE_CANN=ON` builds the `strata_kernels_cann` library and a standalone parity test.
It does not build a model runner. The port targets the 310P AI Core (`dav-m200`, `NPU_ARCH=2002`).

## Build and test

Use Linux, CMake 3.24 or newer and the CANN 8.3.RC1 toolkit. From the repository root, source the
toolkit's `set_env.sh` and choose a separate build directory for each mode. For example:

```sh
source /usr/local/Ascend/ascend-toolkit/set_env.sh
mode=cpu
soc=Ascend310P1
build="$HOME/strata-build/$soc-$mode"
cmake -S engine -B "$build" -DSTRATA_ENABLE_CANN=ON -DSTRATA_CANN_MODE="$mode" -DSOC_VERSION="$soc"
cmake --build "$build" --parallel 4
ctest --test-dir "$build" -V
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

## Operator contracts

The [launchers](../engine/src/kernels/cann/launch.cpp) implement existing `strata::kernels` entry
points. Pass contiguous FP32 device buffers. Supplying an ACL stream queues work asynchronously;
passing `nullptr` waits for the device. The CPU twin uses `AscendC::GmAlloc` buffers and runs synchronously.

* [`add_inplace`, `scale_inplace`, `silu_inplace`](../engine/include/strata/kernels/elementwise.hpp)
  operate on a flat vector. SiLU uses FP32 vector math, not a double-precision exponential.
* `rms_norm_weighted` divides each row by `sqrt(mean(x²) + eps)` and multiplies by `w` if supplied.
* [`gdn_l2_norm`](../engine/include/strata/kernels/gdn.hpp) uses `sqrt(sum(x²) + eps)` without weights.
  The caller applies query scaling separately.

Lengths (row widths for norms) must be multiples of eight floats for 32-byte DMA. Norms fit one
row per tile, at most 2,048 columns. The total element count must fit `uint32_t`. Empty inputs are
no-ops. Unsupported positive shapes throw before dispatch, so the kernel never rounds past a buffer.

The [parity test](../engine/tests/kernels/cann_parity.cpp) checks multi-core tiling, a short final tile,
zero and near-zero rows, optional weights, guards and invalid shapes. It requires exact add and scale
results and compares activation and norm results with a double-precision reference. CPU and simulator
passes do not establish device speed, model quality or end-to-end inference support.
