// Check the actual dense prefill kernels against Strata's scalar weight decoder.
// Power-of-two scales keep the reference exact. The extra 256-wide cases
// also distinguish the original activation sum from the rounded Q8 sum.
#include "../../src/prefill/dense_dp4a.cuh"
#include "strata/quant/dequant.hpp"

#include <cstring>
#include <random>
#include <vector>

namespace {
using strata::quant::Type;

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "pascal_dp4a_parity: %s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

bool run(Type type, int k, cudaStream_t stream, int t = 67, float beta = 1.0f, bool fractional = false,
         bool offset_scratch = false) {
    // Partial tiles on both axes, both beta paths, and untouched columns past N.
    constexpr int n = 73, ld = 80;
    const auto& info = *strata::quant::type_info(type);
    const size_t stride = strata::quant::row_bytes(int(type), k);
    std::mt19937 rng(1349 + int(type));
    std::vector<uint8_t> w(n * stride);
    for (auto& v : w) v = uint8_t(rng());
    for (size_t off = 0; off < w.size(); off += info.bytes) {
        const uint16_t d = __half_as_ushort(__float2half(1.0f / 128));
        std::memcpy(w.data() + off + (type == Type::Q6_K ? 208 : 0), &d, 2);
        if (type == Type::Q4_K || type == Type::Q5_K) std::memcpy(w.data() + off + 2, &d, 2);
    }
    std::vector<uint16_t> x(t * k);
    std::vector<float> rounded(t * k);
    for (int i = 0; i < t * k; ++i) {
        const int group = i / 32;
        const int v = !fractional && group % 11 == 0 ? 0 : i % 32 == 0 ? -127 : int(rng() % 9) - 4;
        const float scale = fractional && group % 2 ? 0.5f : 1.0f;
        rounded[i] = scale * v;
        // One quarter of a Q8 step rounds away in the dot but not in X_sum.
        const float delta = fractional && i % 32 == 1 ? 0.25f * scale : 0.0f;
        x[i] = __half_as_ushort(__float2half(rounded[i] + delta));
    }
    std::vector<float> y(t * ld, 5.0f), row(k);
    uint16_t *dx, *scratch;
    uint8_t* dw;
    float* dy;
    check(cudaMalloc(&dx, x.size() * 2));
    check(cudaMalloc(&dw, w.size()));
    check(cudaMalloc(&dy, y.size() * 4));
    const auto aligned = [](size_t bytes) { return (bytes + 255) & ~size_t(255); };
    const int planes = (type == Type::Q4_K || type == Type::Q5_K) ? 2 : 1;
    const size_t bytes = aligned(x.size()) + planes * aligned(x.size() / 32 * sizeof(float));
    // Eight-byte alignment is valid for the original kernel, but must not
    // enter the paired kernel's 16-byte activation loads.
    const int offset = offset_scratch ? 4 : 0;
    check(cudaMalloc(&scratch, bytes + offset * sizeof(*scratch)));
    check(cudaMemcpyAsync(dx, x.data(), x.size() * 2, cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(dw, w.data(), w.size(), cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(dy, y.data(), y.size() * 4, cudaMemcpyHostToDevice, stream));
    const auto launch = [&](size_t capacity) {
        return strata::prefill::dense_dp4a::try_run(dx, int(type), dw, dy, t, n, k, ld, beta, k,
                                                    scratch + offset, capacity, stream);
    };
    const bool undersized = launch(bytes / 2 - 1);
    const bool ran = launch(bytes / 2);
    check(cudaMemcpyAsync(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    check(cudaFree(dx)); check(cudaFree(dw)); check(cudaFree(dy)); check(cudaFree(scratch));
    if (undersized) {
        std::fprintf(stderr, "%s: accepted undersized scratch\n", info.name);
        return false;
    }
    if (!ran) {
        std::fprintf(stderr, "%s: DP4A launch declined (set STRATA_PREFILL_DENSE_DP4A=1)\n", info.name);
        return false;
    }
    std::vector<float> bias(k, 0.0f);
    for (int j = 0; j < ld; ++j) {
        if (j < n && !strata::quant::dequant_row(type, w.data() + j * stride, row.data(), k)) return false;
        if (j < n && fractional && planes == 2) {
            // Zero d, retaining dmin. The scalar decoder now gives just the
            // signed bias, independent of the kernel's packed scale arithmetic.
            std::vector<uint8_t> b(w.begin() + j * stride, w.begin() + (j + 1) * stride);
            for (size_t off = 0; off < stride; off += info.bytes) b[off] = b[off + 1] = 0;
            if (!strata::quant::dequant_row(type, b.data(), bias.data(), k)) return false;
        }
        for (int i = 0; i < t; ++i) {
            double ref = j < n ? 5.0 * beta : 5.0;
            if (j < n) {
                for (int c = 0; c < k; ++c) {
                    const float q = rounded[i * k + c];
                    const float original = __half2float(__ushort_as_half(x[i * k + c]));
                    ref += double(row[c]) * q + double(bias[c]) * (original - q);
                }
            }
            if (y[i * ld + j] != float(ref)) {
                std::fprintf(stderr, "%s [%d,%d] got %g, expected %g\n", info.name, i, j, y[i * ld + j], ref);
                return false;
            }
        }
    }
    std::printf("%s T=%d K=%d beta=%g%s%s: exact, including padding\n", info.name, t, k, beta,
                fractional ? " fractional" : "", offset_scratch ? " scratch+8" : "");
    return true;
}
}  // namespace

int main() {
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, 0) != cudaSuccess || p.major != 6 || p.minor < 1) {
        std::puts("SKIP: needs Pascal with native DP4A (sm_61 or sm_62)");
        return 77;
    }
    cudaStream_t st;
    check(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    bool ok = run(Type::Q4_K, 2048, st) && run(Type::Q8_0, 2048, st) &&
              run(Type::Q5_K, 512, st) && run(Type::Q6_K, 512, st) &&
              run(Type::Q4_K, 2048, st, 32, 0.0f) && run(Type::Q4_K, 512, st, 43, 0.5f) &&
              run(Type::Q5_K, 512, st, 43, 0.0f) && run(Type::Q8_0, 96, st, 33, 0.0f);
    for (Type type : {Type::Q4_K, Type::Q5_K, Type::Q6_K, Type::Q8_0})
        ok = run(type, 256, st, 33, 0.0f, true) && ok;
    for (Type type : {Type::Q4_K, Type::Q5_K}) {
        ok = run(type, 512, st, 48, 0.5f, true) && ok;
        ok = run(type, 512, st, 49, 0.5f, true) && ok;
        ok = run(type, 512, st, 43, 0.5f, true, true) && ok;
    }
    check(cudaStreamDestroy(st));
    return ok ? 0 : 1;
}
