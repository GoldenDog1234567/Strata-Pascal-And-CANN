#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/gdn.hpp"
#include "fp32.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

#ifdef ASCENDC_CPU_DEBUG
#include "tikicpulib.h"
extern "C" void strata_fp32(uint8_t*, uint8_t*, uint32_t, uint32_t, uint32_t, float, float);
#else
#include "acl/acl.h"
#include "aclrtlaunch_strata_fp32.h"
#endif

namespace strata::kernels {
namespace {
using namespace strata_cann;

// A tile holds one whole row for either norm. Pointwise kernels can use a short last tile.
void launch(Op op, float* x, const float* other, int64_t rows, int64_t cols, float factor, float eps, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    const bool norm = op == rms || op == weighted_rms || op == l2;
    if (cols % 8 || (norm && cols > tile) || rows > UINT32_MAX / cols)
        throw std::invalid_argument("CANN: need whole 32-byte blocks, norm width <= 2048 and <= UINT32_MAX elements");
    if (!x || ((op == add || op == weighted_rms) && !other))
        throw std::invalid_argument("CANN: missing FP32 input");

    const uint32_t n = static_cast<uint32_t>(rows * cols);
    const uint32_t width = norm ? static_cast<uint32_t>(cols) : tile;
    const uint32_t blocks = std::min(8u, 1 + (n - 1) / width);
    auto* data = reinterpret_cast<uint8_t*>(x);
    auto* aux = reinterpret_cast<uint8_t*>(const_cast<float*>(other ? other : x));
    const uint32_t kind = op;
#ifdef ASCENDC_CPU_DEBUG
    (void)stream;
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(strata_fp32, blocks, data, aux, kind, n, width, factor, eps);
#else
    const auto rc = ACLRT_LAUNCH_KERNEL(strata_fp32)(blocks, stream, data, aux, kind, n, width, factor, eps);
    if (rc != ACL_SUCCESS) throw std::runtime_error("CANN: strata_fp32 launch failed: " + std::to_string(rc));
    if (!stream) {
        const auto sync = aclrtSynchronizeDevice();
        if (sync != ACL_SUCCESS) throw std::runtime_error("CANN: device sync failed: " + std::to_string(sync));
    }
#endif
}
}  // namespace

void scale_inplace(float* x, int64_t n, float s, void* stream) {
    launch(scale, x, nullptr, 1, n, s, 0, stream);
}

void add_inplace(float* dst, const float* src, int64_t n, void* stream) {
    launch(add, dst, src, 1, n, 0, 0, stream);
}

void silu_inplace(float* x, int64_t n, void* stream) {
    launch(silu, x, nullptr, 1, n, 0, 0, stream);
}

void rms_norm_weighted(float* x, const float* w, int64_t rows, int64_t cols, float eps, void* stream) {
    if (cols <= 0) return;
    launch(w ? weighted_rms : rms, x, w, rows, cols, 1.0f / static_cast<float>(cols), eps, stream);
}

void gdn_l2_norm(float* x, int64_t rows, int64_t cols, float eps, void* stream) {
    launch(l2, x, nullptr, rows, cols, 1.0f, eps, stream);
}
}  // namespace strata::kernels
