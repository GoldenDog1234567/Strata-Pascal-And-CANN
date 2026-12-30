// Run the same calls against the Ascend C CPU twin or an ACL device, with a double-precision oracle.
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/gdn.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef ASCENDC_CPU_DEBUG
#include "tikicpulib.h"
#else
#include "acl/acl.h"
#endif

namespace {
using namespace strata::kernels;
using Floats = std::vector<float>;
constexpr float guard = 12345.0f;
constexpr float eps = 1e-6f;

#ifndef ASCENDC_CPU_DEBUG
void check(aclError rc, const char* what) {
    if (rc != ACL_SUCCESS) throw std::runtime_error(std::string(what) + ": " + std::to_string(rc));
}
#endif

struct Buffer {
    float* ptr = nullptr;
    const size_t bytes;
    explicit Buffer(const Floats& data) : bytes(data.size() * sizeof(float)) {
#ifdef ASCENDC_CPU_DEBUG
        ptr = static_cast<float*>(AscendC::GmAlloc(bytes));
        if (!ptr) throw std::bad_alloc();
        std::memcpy(ptr, data.data(), bytes);
#else
        void* mem = nullptr;
        check(aclrtMalloc(&mem, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc");
        ptr = static_cast<float*>(mem);
        const auto rc = aclrtMemcpy(ptr, bytes, data.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
        if (rc != ACL_SUCCESS) aclrtFree(mem);
        check(rc, "upload");
#endif
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() {
#ifdef ASCENDC_CPU_DEBUG
        AscendC::GmFree(ptr);
#else
        aclrtFree(ptr);
#endif
    }
    void compare(const char* name, const Floats& expected, void* stream, double tol = 0) const {
        if (expected.size() * sizeof(float) != bytes) throw std::logic_error("unexpected reference size");
        Floats got(expected.size());
#ifdef ASCENDC_CPU_DEBUG
        (void)stream;
        std::memcpy(got.data(), ptr, bytes);
#else
        if (stream) check(aclrtSynchronizeStream(stream), "stream sync");
        check(aclrtMemcpy(got.data(), bytes, ptr, bytes, ACL_MEMCPY_DEVICE_TO_HOST), "download");
#endif
        double worst = 0;
        for (size_t i = 0; i < expected.size(); ++i) {
            const double error = std::abs(double(got[i]) - expected[i]);
            const double bound = expected[i] == guard ? 0 : tol * (1 + std::abs(expected[i]));
            if (!(error <= bound)) {
                std::fprintf(stderr, "%s[%zu]: got %.9g, expected %.9g\n", name, i, got[i], expected[i]);
                throw std::runtime_error("parity mismatch");
            }
            worst = std::max(worst, error);
        }
        std::printf("%s: max abs error %.3g\n", name, worst);
    }
};

void test_norm(int rows, int cols, bool rms, bool weighted, void* stream) {
    Floats x(rows * cols + 8, guard), w(cols);
    for (int c = 0; c < cols; ++c) w[c] = float((c % 19) - 8) / 7;
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c)
            x[r * cols + c] = float(std::sin(0.017 * (r * cols + c)) * (r == 0 ? 0 : r == 1 ? 1e-4 : 2.5));
    Buffer data(x), weights(w);
    if (rms) rms_norm_weighted(data.ptr, weighted ? weights.ptr : nullptr, rows, cols, eps, stream);
    else gdn_l2_norm(data.ptr, rows, cols, eps, stream);
    for (int r = 0; r < rows; ++r) {
        double ss = 0;
        for (int c = 0; c < cols; ++c) {
            const double v = x[r * cols + c];
            ss += v * v;
        }
        const double den = std::sqrt((rms ? ss / cols : ss) + eps);
        for (int c = 0; c < cols; ++c)
            x[r * cols + c] = float(x[r * cols + c] / den * (weighted ? w[c] : 1));
    }
    data.compare(weighted ? "weighted RMS" : rms ? "RMS" : "GDN L2", x, stream, 1e-6);
    if (weighted) weights.compare("read-only weights", w, stream);
}

void run(void* stream) {
    // Eight full tiles plus one DMA block. A core must process a second tile without touching the guard.
    constexpr int n = 8 * 2048 + 8;
    Floats x(n + 8, guard), y(n);
    for (int i = 0; i < n; ++i) {
        x[i] = float(i % 127 - 64) / 8;
        y[i] = float(i % 17 - 8) / 4;
    }
    Buffer data(x), src(y);
    add_inplace(data.ptr, src.ptr, n, stream);
    for (int i = 0; i < n; ++i) x[i] += y[i];
    data.compare("add", x, stream);
    src.compare("read-only addend", y, stream);
    // SiLU covers the conv output, but must stop before the next allocation in the arena.
    constexpr int channels = 10240;
    silu_inplace(data.ptr, channels, stream);
    for (int i = 0; i < channels; ++i) x[i] = float(x[i] / (1.0 + std::exp(-double(x[i]))));
    data.compare("SiLU", x, stream, 1e-6);
    const float s = 1.0f / std::sqrt(128.0f);
    scale_inplace(src.ptr, 2048, s, nullptr);
    for (int i = 0; i < 2048; ++i) y[i] *= s;
    src.compare("scale (default stream)", y, nullptr);
    test_norm(24, 256, true, true, stream);
    test_norm(2, 256, true, false, stream);
    test_norm(16, 128, false, false, stream);
    test_norm(3, 8, false, false, stream);       // a single DMA block
    test_norm(9, 72, true, false, stream);       // partial FP32 vector repeat and uneven row split
    test_norm(3, 2048, true, true, stream);

    scale_inplace(nullptr, 0, 1, stream);
    gdn_l2_norm(nullptr, 0, 128, eps, stream);
    for (int width : {7, 129, 2056}) {
        try {
            rms_norm_weighted(data.ptr, nullptr, 1, width, eps, stream);
            throw std::runtime_error("unsupported width accepted");
        } catch (const std::invalid_argument&) {}
    }
    try {
        gdn_l2_norm(data.ptr, INT64_MAX, 128, eps, stream);
        throw std::runtime_error("overflowing shape accepted");
    } catch (const std::invalid_argument&) {}
}
}  // namespace

int main() {
    void* stream = nullptr;
    int result = 0;
    try {
#ifndef ASCENDC_CPU_DEBUG
        check(aclInit(nullptr), "aclInit");
        check(aclrtSetDevice(0), "device 0");
        check(aclrtCreateStream(&stream), "create stream");
#endif
        run(stream);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "cann_parity: %s\n", e.what());
        result = 1;
    }
#ifndef ASCENDC_CPU_DEBUG
    if (stream) aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
#endif
    return result;
}
