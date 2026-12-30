// Run the same calls against the Ascend C CPU twin or an ACL device, with a double-precision oracle.
#include "strata/artifact/dequant.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/dequant_s2.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/gdn.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/kernels/s2_gemv_q8.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/s_gemv.hpp"
#include "strata/kernels/shared_expert.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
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

template <typename T>
struct Buffer {
    T* ptr = nullptr;
    const size_t bytes;
    explicit Buffer(const std::vector<T>& data) : bytes(data.size() * sizeof(T)) {
#ifdef ASCENDC_CPU_DEBUG
        ptr = static_cast<T*>(AscendC::GmAlloc(bytes));
        if (!ptr) throw std::bad_alloc();
        std::memcpy(ptr, data.data(), bytes);
#else
        void* mem = nullptr;
        check(aclrtMalloc(&mem, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc");
        ptr = static_cast<T*>(mem);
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
    std::vector<T> download(void* stream) const {
        std::vector<T> got(bytes / sizeof(T));
#ifdef ASCENDC_CPU_DEBUG
        (void)stream;
        std::memcpy(got.data(), ptr, bytes);
#else
        if (stream) check(aclrtSynchronizeStream(stream), "stream sync");
        check(aclrtMemcpy(got.data(), bytes, ptr, bytes, ACL_MEMCPY_DEVICE_TO_HOST), "download");
#endif
        return got;
    }
    static void compare_values(const char* name, const T* got, const std::vector<T>& expected, double tol = 0) {
        if (tol == 0) {
            for (size_t i = 0; i < expected.size(); ++i) {
                if (std::memcmp(&got[i], &expected[i], sizeof(T)) != 0)
                    throw std::runtime_error(std::string(name) + ": bit mismatch at " + std::to_string(i) +
                        ", got " + std::to_string(got[i]) + ", expected " + std::to_string(expected[i]));
            }
            std::printf("%s: bit-exact\n", name);
            return;
        }
        double worst = 0;
        for (size_t i = 0; i < expected.size(); ++i) {
            const double error = std::abs(double(got[i]) - expected[i]);
            const double bound = expected[i] == guard ? 0 : tol * (1 + std::abs(expected[i]));
            if (!(error <= bound)) {
                std::fprintf(stderr, "%s[%zu]: got %.9g, expected %.9g\n", name, i, double(got[i]), double(expected[i]));
                throw std::runtime_error("parity mismatch");
            }
            worst = std::max(worst, error);
        }
        std::printf("%s: max abs error %.3g\n", name, worst);
    }
    void compare(const char* name, const std::vector<T>& expected, void* stream, double tol = 0) const {
        if (expected.size() * sizeof(T) != bytes) throw std::logic_error("unexpected reference size");
        compare_values(name, download(stream).data(), expected, tol);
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

Floats signal(int n, double phase, double amplitude = 1) {
    Floats values(n);
    for (int i = 0; i < n; ++i)
        values[i] = float(amplitude * std::sin(phase + i * 0.173) * std::cos(i * 0.051));
    return values;
}

using Bits = std::vector<uint16_t>;
using Bytes = std::vector<uint8_t>;

// Independent packed bytes and reconstruction, including every Q8_K block sum.
Bytes q8_reference(const Floats& x, bool k, Floats& decoded) {
    const size_t block = k ? 256 : 32, stride = k ? 292 : 34;
    Bytes bytes(x.size() / block * stride + 32, 0xa5);
    decoded.assign(x.size() + 8, guard);
    for (size_t i = 0; i < x.size(); i += block) {
        auto* dst = bytes.data() + i / block * stride;
        float peak = 0;
        for (size_t j = 0; j < block; ++j)
            if (std::abs(x[i + j]) > std::abs(peak)) peak = x[i + j];
        const float inv = peak ? -127.f / peak : 0.f;
        const float scale = std::abs(peak) / 127.f;
        const uint16_t h = f16_from_f32(scale);
        const float d = k ? (peak ? 1.f / inv : 0.f) : f32_from_f16(h);
        if (k) std::memcpy(dst, &d, 4);
        else std::memcpy(dst, &h, 2);
        int16_t sums[16]{};
        for (size_t j = 0; j < block; ++j) {
            const double level = k ? std::nearbyint(x[i + j] * inv) :
                                 (x[i + j] ? std::nearbyint(double(x[i + j]) / scale) : 0.);
            const auto q = int8_t(std::clamp(level, -128., 127.));
            dst[(k ? 4 : 2) + j] = uint8_t(q);
            decoded[i + j] = float(q) * d;
            sums[j / 16] += q;
        }
        if (k) std::memcpy(dst + 260, sums, sizeof(sums));
    }
    return bytes;
}

void test_conversion(void* stream) {
    constexpr int n = 2048 + 16;
    auto x = signal(n, 0.37, 30);
    // Include ties in both formats, FP16 denormals, overflow and signed NaN payloads.
    const uint32_t edge[] = {0, 0x80000000, 0x3f801000, 0x3f803000, 0x3f808000, 0x3f818000,
        0x33000000, 0x33800000, 0xb3800000, 0x387fe000, 0x477ff000, 0x7f800000, 0xff800000,
        0x7f800001, 0xffffffff, 0x00018000, 0x477fefff, 0xc77ff000, 0xff800001, 0x7fffffff,
        0x7f7fffff, 0xff7fffff, 0x00008000, 0x80018000, 0x33000001, 0x387fffff};
    std::memcpy(x.data(), edge, sizeof(edge));
    Buffer data(x);
    Bits expected(n + 16, 0x51a7);
    Buffer dst(expected);
    f32_to_f16_bulk(data.ptr, dst.ptr, n, stream);
    std::transform(x.begin(), x.end(), expected.begin(), f16_from_f32);
    dst.compare("FP16 conversion", expected, stream);
    f32_to_bf16_bulk(data.ptr, dst.ptr, n, stream);
    std::transform(x.begin(), x.end(), expected.begin(), bf16_from_f32);
    dst.compare("BF16 conversion", expected, stream);
    data.compare("read-only conversion input", x, stream);
}

void test_projection(int width, int rows, void* stream) {
    const auto x = signal(width, 0.37);
    const auto weights = signal(width * (rows + 8), 2.2, 0.02);
    Bits xb(width), wb(weights.size());
    std::transform(x.begin(), x.end(), xb.begin(), bf16_from_f32);
    std::transform(weights.begin(), weights.end(), wb.begin(), bf16_from_f32);
    Buffer data(x);
    Buffer rounded{Bits(width)}, w(wb);
    Floats y1(rows + 8, guard), y2(16, guard);
    Buffer one(y1), two(y2);
    f32_to_bf16_bulk(data.ptr, rounded.ptr, width, stream);
    bf16_gemv_pair(rounded.ptr, w.ptr, one.ptr, rows, w.ptr + rows * width, two.ptr, 8, width, stream);
    for (int r = 0; r < rows + 8; ++r) {
        double dot = 0;
        for (int i = 0; i < width; ++i)
            dot += double(f32_from_bf16(xb[i])) * f32_from_bf16(wb[r * width + i]);
        (r < rows ? y1[r] : y2[r - rows]) = float(dot);
    }
    one.compare("BF16 pair first", y1, stream, 2e-6);
    two.compare("BF16 pair second", y2, stream, 2e-6);
    bf16_gemv_split(rounded.ptr, w.ptr, two.ptr, width, 8, 32, stream);
    std::copy_n(y1.begin(), 8, y2.begin());
    two.compare("BF16 split", y2, stream, 2e-6);
    bf16_gemv_pair(rounded.ptr, nullptr, nullptr, 0, w.ptr, one.ptr, rows, width, stream);
    one.compare("BF16 one-sided", y1, stream, 2e-6);
    rounded.compare("BF16 activation", xb, stream);
    w.compare("read-only BF16 weights", wb, stream);
}

void test_embedding(int bits, int group, bool with_offset, void* stream) {
    constexpr int n = 320;
    const int bias = bits == 2 ? -1 : bits == 4 ? -7 : -16;
    const int per_byte = 8 / bits;
    std::vector<uint8_t> packed(n / per_byte, 0);
    const auto scale = signal(n / group, 0.24);
    const auto offset = signal(n / group, 2.7);
    Floats expected(n + 8, guard);
    Buffer dst(expected), scales(scale), offsets(offset);
    for (int i = 0; i < n; ++i) {
        const int code = (i * 13 + i / 3) & ((1 << bits) - 1);
        packed[i / per_byte] |= uint8_t(code << ((i % per_byte) * bits));
        volatile float product = float(code + bias) * scale[i / group];
        expected[i] = product + (with_offset ? offset[i / group] : 0.0f);
    }
    Buffer codes(packed);
    embedding_gather(codes.ptr, scales.ptr, with_offset ? offsets.ptr : nullptr, n, bits, bias, group, dst.ptr, stream);
    dst.compare("packed embedding", expected, stream);
    if (bits == 2 && group == 64 && !with_offset) {
        Buffer decoded{Floats(n + 8, guard)};
        dequant_s2(codes.ptr, scales.ptr, decoded.ptr, n / group);
        decoded.compare("S2 decode", expected, nullptr);
    }
    codes.compare("read-only codes", packed, stream);
    scales.compare("read-only scales", scale, stream);
    offsets.compare("read-only offsets", offset, stream);
}

void test_combine(int width, int k, bool shared, void* stream) {
    const auto parts = signal(width * k, 0.17);
    const auto weights = signal(k, 0.3, 0.35);  // intentionally not normalized
    const auto residual = signal(width, 0.19);
    Floats expected(width + 8, guard);
    Buffer x(parts), w(weights), extra(residual), dst(expected);
    moe_combine(x.ptr, w.ptr, shared ? extra.ptr : nullptr, dst.ptr, width, k, stream);
    for (int j = 0; j < width; ++j) {
        double acc = 0;
        for (int i = 0; i < k; ++i) acc += double(weights[i]) * parts[i * width + j];
        expected[j] = float(acc + (shared ? residual[j] : 0));
    }
    dst.compare("MoE combine", expected, stream, 1e-6);
    w.compare("read-only router weights", weights, stream);
    x.compare("read-only expert outputs", parts, stream);
    extra.compare("read-only shared expert", residual, stream);
}

void test_rope(bool inplace, void* stream) {
    constexpr int rows = 11, dim = 256, rot = 64, positions = 41;
    const std::vector<int> pos{0, 1, 7, 40, 3, 8, 11, 17, 9, 0, 4};
    Floats cosines(positions * rot / 2), sines(cosines.size());
    RopeScaling sc;
    if (inplace) {
        sc.type = RopeScalingType::Linear;
        sc.factor = 4;
        build_rope_table(rot, sc, positions, cosines.data(), sines.data());
    } else build_rope_table(rot, sc.freq_base, positions, cosines.data(), sines.data());
    auto src = signal(rows * dim, 0.55);
    src.resize(src.size() + 8, guard);
    Floats expected(src.size(), guard);
    Buffer x(src), dst(expected), c(cosines), s(sines);
    Buffer p(pos);
    rope_neox_apply(x.ptr, inplace ? x.ptr : dst.ptr, rows, dim, rot, c.ptr, s.ptr, p.ptr, stream);
    expected = src;
    for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < rot / 2; ++i) {
            const double angle = pos[r] * std::pow(sc.freq_base, -2.0 * i / rot) / sc.factor;
            const int a = r * dim + i, b = a + rot / 2;
            rope_neox_pair(src[a], src[b], float(std::cos(angle)), float(std::sin(angle)), expected[a], expected[b]);
        }
    }
    (inplace ? x : dst).compare("NEOX RoPE", expected, stream, 3e-7);
    if (!inplace) x.compare("read-only RoPE input", src, stream);
    p.compare("read-only positions", pos, stream);
}

void test_yarn() {
    constexpr int rot = 64, positions = 59;
    RopeScaling sc;
    sc.type = RopeScalingType::YaRN;
    sc.ext_factor = 0.75;
    sc.attn_factor = 1.1;
    sc.factor = 4;
    sc.freq_scale_in = 0.125;  // explicit frequency overrides factor
    sc.orig_ctx = 4096;
    sc.freq_base = 10000;
    Floats c(positions * rot / 2), s(c.size());
    build_rope_table(rot, sc, positions, c.data(), s.data());
    // With this configuration the correction window is [10, 23] in pair units.
    const double mag = 1.1 * (1.0 + 0.1 * std::log(8.0));
    for (int i = 0; i < rot / 2; ++i) {
        const double ramp = 0.75 * (1.f - std::clamp((i - 10.f) / 13.f, 0.f, 1.f));
        for (int p = 0; p < positions; ++p) {
            const double raw = p * std::pow(10000., -2. * i / rot);
            const double angle = raw / 8 * (1 - ramp) + raw * ramp;
            const int j = p * rot / 2 + i;
            if (c[j] != float(std::cos(angle) * mag) || s[j] != float(std::sin(angle) * mag))
                throw std::runtime_error("YaRN table mismatch");
        }
    }
    std::puts("YaRN table: bit-exact");
}

void test_rows(void* stream) {
    test_yarn();
    test_embedding(2, 64, false, stream);
    test_embedding(4, 16, true, stream);
    test_embedding(8, 32, true, stream);
    test_combine(2560, 10, true, stream);
    test_combine(520, 3, false, stream);
    test_rope(false, stream);
    test_rope(true, stream);
}

void test_conv(int channels, void* stream) {
    auto history = signal(3 * channels, 0.37);
    history.resize(history.size() + 8, guard);
    const auto weights = signal(4 * channels, 0.89);
    Floats result(channels + 8, guard);
    Buffer state(history), w(weights), dst(result);
    for (int t = 0; t < 2; ++t) {
        const auto data = signal(channels, 1.3 + t);
        Buffer x(data);
        gdn_conv_step(state.ptr, x.ptr, w.ptr, dst.ptr, channels, 4, stream);
        for (int c = 0; c < channels; ++c) {
            auto* h = &history[3 * c];
            double acc = double(data[c]) * weights[4 * c + 3];
            for (int i = 0; i < 3; ++i) acc += double(h[i]) * weights[4 * c + i];
            result[c] = float(acc);
            h[0] = h[1];
            h[1] = h[2];
            h[2] = data[c];
        }
        dst.compare("conv", result, stream, 5e-7);
        state.compare("conv history", history, stream);
        x.compare("read-only conv input", data, stream);
    }
    w.compare("read-only conv weights", weights, stream);
}

void test_gdn(int s, int hk, int hv, void* stream) {
    constexpr int tokens = 2;
    auto a = signal(tokens * hv, 0.4, 5);
    auto b = signal(tokens * hv, 1.2, 4);
    const auto dt = signal(hv, 0.7);
    Floats decay(hv), gates(tokens * hv + 8, guard);
    for (int h = 0; h < hv; ++h) decay[h] = -0.2f - float(h % 13) / 17;
    a[0] = 100;
    a[1] = -100;
    a[2] = -18;
    b[0] = -100;
    b[1] = 100;
    b.resize(b.size() + 8, guard);
    Buffer alpha(a), bias(dt), ssm_a(decay), gate(gates), beta(b);
    gdn_gate(alpha.ptr, bias.ptr, ssm_a.ptr, gate.ptr, tokens, hv, stream);
    gdn_beta_gate(beta.ptr, tokens * hv, stream);
    for (int i = 0; i < tokens * hv; ++i) {
        const double x = double(a[i]) + dt[i % hv];
        gates[i] = float((x > 20 ? x : std::log1p(std::exp(x))) * decay[i % hv]);
        b[i] = float(1 / (1 + std::exp(-double(b[i]))));
    }
    gate.compare("GDN gate", gates, stream, 5e-7);
    beta.compare("GDN beta", b, stream, 3e-7);
    alpha.compare("read-only alpha", a, stream);
    bias.compare("read-only dt", dt, stream);
    ssm_a.compare("read-only ssm_a", decay, stream);

    auto st = signal(hv * s * s, 1.8, 0.15);
    st.resize(st.size() + 8, guard);
    Floats out(hv * s + 8, guard), norm(hv * s + 8, guard);
    const auto gamma = signal(s, 1.1);
    Buffer state(st), o(out), y(norm), w(gamma);
    for (int t = 0; t < tokens; ++t) {
        const auto q = signal(hk * s, 1.25 + t, 1.0 / s);
        const auto k = signal(hk * s, 2.7 + t, 1.0 / std::sqrt(s));
        const auto v = signal(hv * s, 0.41 + t);
        const auto z = signal(hv * s, 0.12 + t, 4);
        Buffer dq(q), dk(k), dv(v), dz(z);
        gdn_step(state.ptr, dq.ptr, dk.ptr, dv.ptr, gate.ptr + t * hv, beta.ptr + t * hv,
                 o.ptr, {s, hk, hv}, stream);
        gdn_out_norm(o.ptr, dz.ptr, w.ptr, y.ptr, hv, s, eps, stream);
        // Independent column-wise oracle. Check every updated state element as well as its readout.
        for (int h = 0; h < hv; ++h) {
            const int base = h % hk * s;
            const double d = std::exp(double(gates[t * hv + h]));
            double ss = 0;
            for (int j = 0; j < s; ++j) {
                const int col = h * s + j;
                double sk = 0, dot = 0;
                for (int i = 0; i < s; ++i) sk += d * st[i * hv * s + col] * k[base + i];
                const double delta = (v[col] - sk) * b[t * hv + h];
                for (int i = 0; i < s; ++i) {
                    auto& cell = st[i * hv * s + col];
                    cell = float(d * cell + k[base + i] * delta);
                    dot += double(cell) * q[base + i];
                }
                out[col] = float(dot);
                ss += dot * dot;
            }
            for (int j = 0; j < s; ++j) {
                const int col = h * s + j;
                norm[col] = float(out[col] / std::sqrt(ss / s + eps) * gamma[j] / (1 + std::exp(-double(z[col]))));
            }
        }
        state.compare("GDN state", st, stream, 1e-6);
        o.compare("GDN readout", out, stream, 1e-6);
        y.compare("GDN out norm", norm, stream, 1e-5);
        dq.compare("read-only query", q, stream);
        dk.compare("read-only key", k, stream);
        dv.compare("read-only value", v, stream);
        dz.compare("read-only z", z, stream);
    }
    w.compare("read-only gamma", gamma, stream);
}

template <typename Call>
void expect_invalid(Call call) {
    try { call(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid launch accepted");
}

void test_gr(int width, int hc, int rank, void* stream) {
    const GrShapes s{width, hc, rank};
    const int n = width * hc;
    const size_t bytes = gr_workspace_bytes(s);
    Buffer storage{Floats(bytes / 4 + 8, guard)};
    GrWorkspace ws;
    gr_workspace_init(s, storage.ptr, ws);
    if (ws.bytes != bytes || bytes != size_t(10 * n + 6 * rank)) throw std::logic_error("GR scratch size");
    expect_invalid([&] { gr_workspace_bytes({INT64_MAX, 4, 320}); });
    expect_invalid([&] { GrWorkspace bad; gr_workspace_init(s, storage.ptr + 1, bad); });
    auto matrix = [](int count, uint32_t seed, float scale) {
        Bits result(count);
        for (auto& v : result) {
            seed = 1664525 * seed + 1013904223;
            v = bf16_from_f32((int(seed >> 24) - 128) * scale / 128);
        }
        return result;
    };
    auto down = matrix(n * rank, 12, 3.f / std::sqrt(n));
    auto up = matrix(rank * n, 73, 2.f / std::sqrt(rank));
    auto wi = matrix(hc * n, 91, 2.f / std::sqrt(n));
    Buffer wd(down), wu(up), inj(wi);
    auto r = signal(n, .15), norm = signal(n, .7, .4), block = signal(width, .47, .3);
    for (int i = 0; i < n; ++i) { r[i] *= i / width + 1; norm[i] += 1; }
    Floats mix(width + 8, guard), injection(hc + 8, guard), next(n + 8, guard);
    Buffer residual(r), gamma(norm), value(block), mixed(mix), inject(injection), result(next);
    auto short_ws = ws;
    --short_ws.bytes;
    expect_invalid([&] { gr_read(residual.ptr, gamma.ptr, wd.ptr, wu.ptr, inj.ptr, eps, s, short_ws,
                                 mixed.ptr, inject.ptr, stream); });
    auto dot = [](const Bits& weights, int row, const Bits& x) {
        double sum = 0;
        for (size_t j = 0; j < x.size(); ++j)
            sum += double(f32_from_bf16(weights[row * x.size() + j])) * f32_from_bf16(x[j]);
        return float(sum);
    };
    for (int step = 0; step < (width == 2560 ? 1 : 3); ++step) {
        auto* src = step ? result.ptr : residual.ptr;
        const bool head = step == 2;
        gr_read(src, gamma.ptr, wd.ptr, wu.ptr, head ? nullptr : inj.ptr, eps, s, ws, mixed.ptr, inject.ptr, stream);
        const auto scratch = storage.download(stream);
        Floats xn(n), lo(rank), gated(n);
        Bits xq(n), lq(rank);
        for (int c = 0; c < hc; ++c) {
            double ss = 0;
            for (int d = 0; d < width; ++d) { const double v = r[c * width + d]; ss += v * v; }
            for (int d = 0; d < width; ++d) {
                const int i = c * width + d;
                xn[i] = float(r[i] * norm[i] / std::sqrt(ss / width + eps));
                xq[i] = bf16_from_f32(scratch[i]);
            }
        }
        Buffer<float>::compare_values("GR xn", scratch.data(), xn, 2e-6);
        Bits actual(n + rank);
        std::memcpy(actual.data(), scratch.data() + n, actual.size() * 2);
        Buffer<uint16_t>::compare_values("GR rounded xn", actual.data(), xq);
        const float* got_lo = scratch.data() + 2 * n + (rank + n) / 2;
        for (int k = 0; k < rank; ++k) {
            const float p = dot(down, k, xq) / hc;
            lo[k] = p / (1.f + std::exp(-p));
            lq[k] = bf16_from_f32(got_lo[k]);
        }
        Buffer<float>::compare_values("GR lo", got_lo, lo, 3e-6);
        Buffer<uint16_t>::compare_values("GR rounded lo", actual.data() + n, lq);
        Buffer<float>::compare_values("GR scratch guard", got_lo + rank, Floats(8, guard));
        std::fill_n(mix.begin(), width, 0.f);
        for (int i = 0; i < n; ++i) {
            gated[i] = xn[i] / (1.f + std::exp(-dot(up, i, lq)));
            mix[i % width] += gated[i] / hc;
        }
        Buffer<float>::compare_values("GR gated", got_lo - n, gated, 3e-6);
        mixed.compare("GR mixed", mix, stream, 3e-6);
        if (!head) for (int c = 0; c < hc; ++c) injection[c] = dot(wi, c, xq);
        inject.compare("GR inject", injection, stream, 3e-6);
        if (head) break;
        gr_write(src, value.ptr, inject.ptr, s, result.ptr, stream);
        for (int i = 0; i < n; ++i)
            next[i] = r[i] + 2.f * block[i % width] / (1.f + std::exp(-injection[i / width] / hc));
        result.compare("GR residual", next, stream, 4e-6);
        if (!step) residual.compare("read-only GR input", r, stream);
        r = result.download(stream);
    }
    Buffer zeros{Floats(hc)};
    gr_write(result.ptr, value.ptr, zeros.ptr, s, result.ptr, stream);
    for (int i = 0; i < n; ++i) r[i] += block[i % width];
    result.compare("GR zero injection", r, stream);
    gamma.compare("read-only gamma", norm, stream);
    value.compare("read-only block", block, stream);
    wd.compare("read-only down", down, stream);
    wu.compare("read-only up", up, stream);
    inj.compare("read-only inject", wi, stream);
}

Bytes scaled_reference(const Floats& x, Floats& scales, Floats& decoded) {
    Bytes bytes(x.size() / 32 * 34 + 32, 0xa5);
    scales.assign(x.size() / 32 + 8, guard);
    decoded.resize(x.size());
    for (size_t i = 0; i < x.size(); i += 32) {
        float peak = 0;
        for (int j = 0; j < 32; ++j) peak = std::max(peak, std::abs(x[i + j]));
        const float d = scales[i / 32] = peak / 127.f;
        const float inv = d ? 1.f / d : 0.f;
        auto* block = bytes.data() + i / 32 * 34;
        const uint16_t h = f16_from_f32(d);
        std::memcpy(block, &h, 2);
        for (int j = 0; j < 32; ++j) {
            volatile float t = x[i + j] == 0 ? 0.f : x[i + j] * inv;
            const int q = int(std::clamp(t + std::copysign(.5f, t), -127.f, 127.f));
            block[2 + j] = uint8_t(q);
            decoded[i + j] = q * d;
        }
    }
    return bytes;
}

void test_scaled(int n, void* stream) {
    auto x = signal(n, .2, 2.1), up = signal(n, .73);
    std::fill_n(x.begin(), 32, 0.f);
    if (n >= 128) {
        x[32] = 127.f;
        x[33] = .5f; x[34] = -.5f; x[35] = -2.5f; x[36] = 4.5f;
        x[37] = std::nextafter(4.5f, 0.f); x[38] = std::nextafter(4.5f, 5.f);
        for (int i = 64; i < 96; ++i) x[i] *= 0x1p-121f;
        for (int i = 96; i < 128; ++i) x[i] *= 0x1p-65f;
    }
    if (n >= 192) {
        // A rounded-to-zero scale, then a nonzero scale with an overflowing
        // reciprocal. Zero lanes in either block must remain zero.
        for (int j = 0; j < 32; ++j) {
            x[128 + j] = (j - 16) * std::numeric_limits<float>::denorm_min();
            x[160 + j] = (j - 16) * 0x1p-128f;
        }
    }
    Floats scales, decoded;
    auto ref = scaled_reference(x, scales, decoded);
    Buffer data(x), w(up), d{Floats(scales.size(), guard)};
    Buffer blocks{Bytes(ref.size(), 0xa5)};
    quantize_q8_0_scaled(data.ptr, blocks.ptr, d.ptr, n, stream);
    d.compare("Q8 expert scales", scales, stream);
    blocks.compare("Q8 expert blocks", ref, stream);
    data.compare("read-only scaled x", x, stream);
    swilu_quantize_q8_0_scaled(data.ptr, w.ptr, data.ptr, n, 1, blocks.ptr, d.ptr, stream);
    for (int i = 0; i < n; ++i) x[i] = x[i] / (1.f + std::exp(-x[i])) * up[i];
    data.compare("expert SwiGLU", x, stream, 2e-6);
    ref = scaled_reference(data.download(stream), scales, decoded);
    blocks.compare("SwiGLU Q8 blocks", ref, stream);
    d.compare("SwiGLU scales", scales, stream);
    quantize_q8_0_scaled(data.ptr, blocks.ptr, d.ptr, n, stream);
    blocks.compare("split Q8 blocks", ref, stream);
    d.compare("split scales", scales, stream);
    expect_invalid([&] { quantize_q8_0_scaled(data.ptr, blocks.ptr, d.ptr, n - 1, stream); });
    expect_invalid([&] { quantize_q8_0_scaled(data.ptr, blocks.ptr, nullptr, n, stream); });
}

void test_hits(void* stream) {
    using namespace cpu;
    using cpu::H;
    constexpr int k = 10;
    const std::vector<int> route{9, 5, 19, 17, 3, 20, 1, 63, 24, 40};
    std::vector<int> initial(k + 4, -9);
    Buffer ids(route), slots(initial), dst(initial), count{std::vector<int>(4, -9)};
    const auto size = moe_hit_grouped_scratch_bytes(k, H, FF);
    Buffer scratch{Floats(size / 4 + 8, guard)};
    expect_invalid([&] { moe_hit_grouped_scratch_bytes(INT64_MAX, H, FF); });
    const auto x = signal(H, .39);
    Floats scales, decoded;
    auto blocks = scaled_reference(x, scales, decoded);
    Floats unscaled;
    Buffer input(q8_reference(x, false, unscaled));
    // A hit must read the FP32 scales even if every block header is zero.
    for (int i = 0; i < H / 32; ++i) blocks[i * 34] = blocks[i * 34 + 1] = 0;
    Buffer poisoned(blocks);
    Buffer d(scales);
    Bytes blob(k * BLOB);
    for (int slot = 0; slot < k; ++slot) {
        auto* p = blob.data() + slot * BLOB;
        for (size_t i = 0; i < O_GU_SCALES; ++i) p[i] = uint8_t(i * 137 + (i / 71) * 3 + slot * 51);
        for (size_t i = O_GU_SCALES; i < BLOB; i += 2) {
            const uint16_t h = f16_from_f32((int(i / 2 % 11) - 5) / 512.f);
            std::memcpy(p + i, &h, 2);
        }
    }
    Buffer arena(blob);
    Floats expected(k * H + 8, guard);
    Buffer result(expected);
    auto select = [&](int n) {
        std::vector<int> table(NE, -1), a = initial, b = initial;
        for (int j = 0; j < n; ++j) {
            const int rank = n <= 2 ? 3 + 4 * j : j;
            table[route[rank]] = a[j] = n <= 2 ? 1 - j : k - 1 - j;
            b[j] = rank;
        }
        Buffer resident(table);
        moe_hit_select(ids.ptr, resident.ptr, k, NE, slots.ptr, dst.ptr, count.ptr, stream);
        count.compare("hit count", {n, -9, -9, -9}, stream);
        slots.compare("hit slots", a, stream);
        dst.compare("hit ranks", b, stream);
    };
    auto reference = [&](int slot, int rank, bool fp32, int hit) {
        const auto* p = blob.data() + slot * BLOB;
        auto dot = [&](const Floats& act, int row, int width, size_t codes, size_t weights) {
            double sum = 0;
            for (int j = 0; j < width; ++j) {
                const int i = row * width + j;
                const int code = int((p[codes + i / 4] >> (2 * (j % 4))) & 3) - 1;
                uint16_t h;
                std::memcpy(&h, p + weights + 2 * (i / 64), 2);
                sum += code * double(act[j]) * f32_from_f16(h);
            }
            return float(sum);
        };
        Floats gu(2 * FF), mid(FF), z, sd, act;
        if (fp32) act = decoded;
        else act = unscaled;
        for (int i = 0; i < 2 * FF; ++i) gu[i] = dot(act, i, H, O_GU_CODES, O_GU_SCALES);
        const auto tmp = scratch.download(stream);
        Buffer<float>::compare_values("expert gate/up", tmp.data() + hit * 2 * FF, gu, 2e-6);
        for (int i = 0; i < FF; ++i) mid[i] = gu[2*i] / (1.f + std::exp(-gu[2*i])) * gu[2*i+1];
        if (fp32) scaled_reference(mid, sd, z);
        else q8_reference(mid, false, z);
        for (int i = 0; i < H; ++i) expected[rank * H + i] = dot(z, i, FF, O_D_CODES, O_D_SCALES);
        Buffer<float>::compare_values("expert scratch guard", tmp.data() + size / 4, Floats(8, guard));
    };
    select(0);
    auto run = [&] { moe_hit_grouped_s2_dev(arena.ptr, slots.ptr, dst.ptr, count.ptr, k, BLOB, poisoned.ptr,
                                           scratch.ptr, result.ptr, stream, d.ptr); };
    run();
    result.compare("no hits", expected, stream);
    select(1);
    moe_hit_grouped_s2(arena.ptr, slots.ptr, dst.ptr, 1, BLOB, input.ptr, scratch.ptr, result.ptr, stream);
    reference(1, 3, false, 0);
    result.compare("one unscaled hit", expected, stream, 2e-6);
    select(2);
    run();
    reference(1, 3, true, 0);
    reference(0, 7, true, 1);
    result.compare("grouped scaled hits", expected, stream, 2e-6);
    auto parts = signal(k * H, .37);
    Buffer rows(parts);
    moe_hit_add(rows.ptr, result.ptr, dst.ptr, count.ptr, k, H, stream);
    for (int rank : {3, 7}) for (int i = 0; i < H; ++i) parts[rank * H + i] += expected[rank * H + i];
    rows.compare("hit add keeps misses", parts, stream, 2e-6);
    select(k);
    run();
    for (int i = 0; i < k; ++i) reference(k - 1 - i, i, true, i);
    result.compare("all ten scaled hits", expected, stream, 2e-6);
    // The next token cannot reuse stale rows. Invalid device counts must
    // leave the whole destination untouched, including the trailing guard.
    Buffer invalid{std::vector<int>{k + 1}};
    moe_hit_grouped_s2_dev(arena.ptr, slots.ptr, dst.ptr, invalid.ptr, k, BLOB, poisoned.ptr,
                           scratch.ptr, rows.ptr, stream, d.ptr);
    moe_hit_add(rows.ptr, result.ptr, dst.ptr, invalid.ptr, k, H, stream);
    rows.compare("invalid hit count", parts, stream, 2e-6);
    Buffer bad_rank{std::vector<int>{1}}, one{std::vector<int>{1}};
    moe_hit_grouped_s2_dev(arena.ptr, slots.ptr, bad_rank.ptr, one.ptr, 1, BLOB, poisoned.ptr,
                           scratch.ptr, rows.ptr, stream, d.ptr);
    rows.compare("rank outside capacity", parts, stream, 2e-6);
    arena.compare("read-only S2 blobs", blob, stream);
    ids.compare("read-only routes", route, stream);
}

void test_greedy(void* stream) {
    SamplerParams p;
    for (int n : {3, 2051, 248320}) {
        Floats x(n * 2, -9.f);
        x[n - 1] = 5.f; x[n + 1] = x[2 * n - 1] = -1.f;
        Buffer values(x);
        Buffer out{std::vector<int>(4, -1)};
        p.temperature = 1.e-6f;
        sample_tokens(values.ptr, 2, n, nullptr, 0, p, out.ptr, stream);
        out.compare("greedy token", {n - 1, 1, -1, -1}, stream);
        p.temperature = 1.f;
        expect_invalid([&] { sample_tokens(values.ptr, 2, n, nullptr, 0, p, out.ptr, stream); });
    }
}

void test_quant(void* stream) {
    constexpr int n = 2560;
    auto x = signal(n, 0.83, 3.75);
    std::fill_n(x.begin(), 256, 0.f);
    // Equal magnitudes across reduction repeats, both signed orders and exact half ties.
    x[256] = x[512 + 231] = 127;
    x[512] = x[256 + 177] = -127;
    for (int j = 1; j < 32; ++j) x[256 + j] = (j - 16) + 0.5f;
    // False ties: dividing these two FP32 values in FP32 can round onto .5.
    x[768] = 3.875f;
    for (int j = 1; j < 32; ++j) x[768 + j] = (j - 16.5f) * (x[768] / 127.f);
    Floats r0, rk;
    const auto small = q8_reference(x, false, r0), large = q8_reference(x, true, rk);
    Bits bf(n + 16, 0xbeef);
    Buffer bits(bf);
    std::transform(x.begin(), x.end(), bf.begin(), bf16_from_f32);
    Buffer src(x), dst{Floats(n + 8, guard)};
    Buffer a{Bytes(small.size(), 0xa5)}, b{Bytes(large.size(), 0xa5)};
    quantize_act_images(src.ptr, n, a.ptr, b.ptr, bits.ptr, stream);
    a.compare("fused Q8_0", small, stream);
    b.compare("fused Q8_K", large, stream);
    bits.compare("fused BF16", bf, stream);
    dequant_q8_0(a.ptr, dst.ptr, n, stream);
    dst.compare("Q8_0 reconstruction", r0, stream);
    dequant_q8_K(b.ptr, dst.ptr, n, stream);
    dst.compare("Q8_K reconstruction", rk, stream);
    a.compare("read-only Q8_0", small, stream);
    b.compare("read-only Q8_K", large, stream);
    Buffer single{Bytes(20 * 34 + 32, 0xa5)}, super{Bytes(large.size(), 0xa5)};
    quantize_q8_0(src.ptr, single.ptr, 640, stream);
    quantize_q8_K(src.ptr, super.ptr, n, stream);
    single.compare("Q8_0 width 640", q8_reference(Floats(x.begin(), x.begin() + 640), false, r0), stream);
    super.compare("Q8_K", large, stream);
    Buffer bf_only{Bits(n + 16, 0xbeef)};
    quantize_act_images(src.ptr, n, nullptr, nullptr, bf_only.ptr, stream);
    bf_only.compare("BF16-only activation", bf, stream);
    Floats tiny(96);
    const float unit = std::numeric_limits<float>::denorm_min();
    for (int j = 0; j < 32; ++j) {
        tiny[j] = (j - 16) * unit;
        tiny[32 + j] = (11 - j) * 9 * unit;
        tiny[64 + j] = (j - 14) * 0x1p-125f;
    }
    Buffer small_src(tiny);
    Buffer tiny_dst{Bytes(3 * 34 + 32, 0xa5)};
    quantize_q8_0(small_src.ptr, tiny_dst.ptr, 96, stream);
    tiny_dst.compare("Q8_0 subnormal scales", q8_reference(tiny, false, r0), stream);
    src.compare("read-only quant input", x, stream);
    expect_invalid([&] { quantize_q8_0(src.ptr, a.ptr, 33, stream); });
    expect_invalid([&] { quantize_q8_K(src.ptr, b.ptr, 640, stream); });
    expect_invalid([&] { quantize_act_images(src.ptr, 32, a.ptr, nullptr, nullptr, stream); });
    expect_invalid([&] { quantize_act_images(src.ptr, 32, nullptr, nullptr, bf_only.ptr, stream); });
    expect_invalid([&] { quantize_q8_0(src.ptr, nullptr, 32, stream); });
    expect_invalid([&] { dequant_q8_K(b.ptr, dst.ptr, int64_t(1) << 32, stream); });
}

void test_matrix(int width, int rows, SForm form, void* stream) {
    const auto input = signal(width, 0.41, 1.75);
    const bool k = form.act_kind != 0;
    const int per_byte = 8 / form.code_bits;
    const int groups = rows * width / form.group_elems;
    const auto s = signal(groups, 0.2, 0.025 / (1 << (form.code_bits - 2)));
    const auto o = signal(groups, 0.7, 0.004);
    Floats decoded, expected(rows + 8, guard);
    auto image = q8_reference(input, k, decoded);
    Bytes packed(rows * width / per_byte);
    Buffer out(expected), src(input), scale(s), offset(o);
    Buffer a{Bytes(image.size(), 0xa5)};
    if (k) quantize_q8_K(src.ptr, a.ptr, width, stream);
    else quantize_q8_0(src.ptr, a.ptr, width, stream);
    for (int r = 0; r < rows; ++r) {
        double dot = 0;
        for (int j = 0; j < width; ++j) {
            const int i = r * width + j, g = i / form.group_elems;
            const int c = (13 * i + i / 7 + r * 19) % (1 << form.code_bits);
            packed[i / per_byte] |= uint8_t(c << ((i % per_byte) * form.code_bits));
            const int level = form.codebook == Codebook::Iq4Nl ? strata::kvalues_iq4nl[c] : c + form.code_bias;
            const float weight = level * s[g] + (form.has_offset ? o[g] : 0.f);
            dot += double(weight) * decoded[j];
        }
        expected[r] = float(dot);
    }
    Buffer codes(packed);
    auto* bias = form.has_offset ? offset.ptr : nullptr;
    if (form.code_bits == 2)
        s2_gemv_q8(a.ptr, codes.ptr, scale.ptr, out.ptr, width, rows, 32, stream);
    else if (k)
        s_gemv_q8k_split(a.ptr, codes.ptr, scale.ptr, bias, out.ptr, width, rows, form, stream);
    else
        s_gemv_q8_0_split(a.ptr, codes.ptr, scale.ptr, bias, out.ptr, width, rows, form, stream);
    out.compare(form.code_bits == 2 ? "S2 GEMV" : k ? "Q8_K GEMV" : "Q8_0 GEMV", expected, stream, 2e-6);
    a.compare("read-only quantized input", image, stream);
    codes.compare("read-only matrix codes", packed, stream);
    scale.compare("read-only matrix scales", s, stream);
    offset.compare("read-only matrix offsets", o, stream);
    if (form.code_bits == 2) {
        expect_invalid([&] { s2_gemv_q8(a.ptr, codes.ptr, scale.ptr, out.ptr, width, rows, 3, stream); });
        expect_invalid([&] { s_gemv_q8_0_split(a.ptr, codes.ptr, scale.ptr, offset.ptr, out.ptr, width, rows, form, stream); });
        form.group_elems = 48;
        expect_invalid([&] { s_gemv_q8k(a.ptr, codes.ptr, scale.ptr, nullptr, out.ptr, width, rows, form, stream); });
    }
}

void test_gemv(void* stream) {
    test_matrix(2560, 16, {}, stream);
    test_matrix(640, 72, {}, stream);
    test_matrix(2560, 8, {4, -8, 64, Codebook::Affine, true, 1}, stream);
    test_matrix(640, 8, {4, 0, 32, Codebook::Iq4Nl, false, 0}, stream);
    test_matrix(256, 8, {4, -8, 32, Codebook::Affine, true, 1}, stream);
    test_matrix(512, 8, {4, 0, 32, Codebook::Iq4Nl, false, 1}, stream);
    test_matrix(8192, 8, {8, -16, 16, Codebook::Affine, true, 1}, stream);
}

void test_swilu(bool k, void* stream) {
    const int n = k ? 256 : 640;
    auto g = signal(n, .74, 4.1);
    const auto u = signal(n, .13, 1.5);
    g.resize(n + 8, guard);
    Floats expected(n + 8, guard), decoded;
    Buffer gate(g), up(u), dst(expected);
    Buffer bytes{Bytes((k ? n / 256 * 292 : n / 32 * 34) + 32, 0xa5)};
    if (k) swilu_quantize_q8_K(gate.ptr, up.ptr, dst.ptr, n, 1, bytes.ptr, stream);
    else swilu_quantize_q8_0(gate.ptr, up.ptr, gate.ptr, n, 0, bytes.ptr, stream);
    for (int i = 0; i < n; ++i) expected[i] = float(g[i] / (1. + std::exp(-double(g[i])))) * u[i];
    const auto& result = k ? dst : gate;
    result.compare("SwiGLU products", expected, stream, 1e-6);
    auto products = result.download(stream);
    products.resize(n);
    bytes.compare("SwiGLU packed image", q8_reference(products, k, decoded), stream);
    if (k) gate.compare("read-only SwiGLU gate", g, stream);
    up.compare("read-only SwiGLU up", u, stream);
    expect_invalid([&] { swilu_quantize_q8_0(gate.ptr, up.ptr, dst.ptr, n, 2, bytes.ptr, stream); });
}

void test_shared(void* stream) {
    // Different images for gate and up; the 32-wide down input can only use Q8_0.
    constexpr int width = 256, ff = 32;
    const SForm gate_form{4, -8, 32, Codebook::Affine, true, 1}, up_form{},
                down_form{8, -16, 32, Codebook::Affine, false, 0};
    const auto x = signal(width, .39, 1.25), weight = signal(width, .77, .027);
    Floats x0, xk, hidden(ff), h0, expected(width + 8, guard);
    const auto small = q8_reference(x, false, x0), large = q8_reference(x, true, xk);
    Bits bf(width), w(width);
    double dot = 0;
    for (int j = 0; j < width; ++j) {
        bf[j] = bf16_from_f32(x[j]);
        w[j] = bf16_from_f32(weight[j]);
        dot += double(f32_from_bf16(bf[j])) * f32_from_bf16(w[j]);
    }
    Bytes gate(width * ff / 2), up(width * ff / 4), down(width * ff);
    const auto gs = signal(width * ff / 32, .41, .019), off = signal(width * ff / 32, .54, .006);
    const auto us = signal(width * ff / 64, .84, .062), ds = signal(width, .19, .012);
    for (int r = 0; r < ff; ++r) {
        double g = 0, u = 0;
        for (int j = 0; j < width; ++j) {
            const int i = r * width + j, a = (r * 3 + j / 5 + j) % 16, b = (j / 8 + r + j) % 4;
            gate[i / 2] |= a << (4 * (i % 2));
            up[i / 4] |= b << (2 * (i % 4));
            g += double(xk[j]) * ((a - 8) * gs[i / 32] + off[i / 32]);
            u += double(x0[j]) * ((b - 1) * us[i / 64]);
        }
        hidden[r] = float(g / (1 + std::exp(-g))) * float(u);
    }
    q8_reference(hidden, false, h0);
    for (int r = 0; r < width; ++r) {
        double y = 0;
        for (int j = 0; j < ff; ++j) {
            const int code = (r + 7 * j) % 32;
            down[r * ff + j] = code;
            y += double(h0[j]) * ((code - 16) * ds[r]);
        }
        expected[r] = float(y / (1. + std::exp(-dot)));
    }
    const int size = int(shared_expert_scratch_bytes(ff) / sizeof(float));
    Buffer a(small), b(large), gc(gate), uc(up), dc(down);
    Buffer act(bf), scalar(w);
    Buffer gscale(gs), offsets(off), uscale(us), dscale(ds), scratch{Floats(size + 8, guard)};
    Buffer result{Floats(width + 8, guard)};
    NativeSharedWeights native{};
    const auto run = [&](const SForm& form) {
        shared_expert(a.ptr, b.ptr, act.ptr, gate_form, gc.ptr, gscale.ptr, offsets.ptr,
                      up_form, uc.ptr, uscale.ptr, nullptr, form, dc.ptr, dscale.ptr, nullptr,
                      scalar.ptr, scratch.ptr, result.ptr, width, ff, 32, stream, nullptr, &native);
    };
    auto invalid = down_form;
    invalid.act_kind = 1;
    expect_invalid([&] { run(invalid); });
    scratch.compare("unchanged scratch on invalid down", Floats(size + 8, guard), stream);
    run(down_form);
    result.compare("shared expert", expected, stream, 2e-6);
    const auto work = scratch.download(stream);
    if (!std::all_of(work.begin() + size, work.end(), [](float v) { return v == guard; }))
        throw std::runtime_error("shared expert scratch overrun");
    a.compare("read-only shared Q8_0", small, stream);
    b.compare("read-only shared Q8_K", large, stream);
    scalar.compare("read-only scalar gate", w, stream);
    act.compare("read-only shared BF16", bf, stream);
}

void test_router(int n, int experts, int k, void* stream) {
    auto x = signal(n * experts, 0.27, 3.0);
    std::fill_n(x.begin(), experts, -3.f);  // every expert ties
    x[experts + 1] = x[2 * experts - 1] = 105.f;
    x[experts + 2] = -200.f;
    if (n > 3) {
        std::fill_n(x.begin() + 3 * experts, experts, 1.f);
        x[4 * experts - 1] = std::nextafter(1.f, 2.f);
    }
    std::vector<int> order(experts), ids(n * k + 8, -7);
    Floats weights(n * k + 8, guard);
    Buffer src(x), w(weights);
    Buffer picked(ids);
    router_top10(src.ptr, n, experts, k, picked.ptr, w.ptr, stream);
    for (int t = 0; t < n; ++t) {
        const auto* row = x.data() + t * experts;
        std::iota(order.begin(), order.end(), 0);
        const double peak = *std::max_element(row, row + experts);
        std::vector<double> probs(experts);
        for (int i = 0; i < experts; ++i) probs[i] = std::exp(row[i] - peak);
        const double total = std::accumulate(probs.begin(), probs.end(), 0.);
        const float inv = float(1. / total);  // CUDA rounds the reciprocal before multiplying.
        for (auto& p : probs) p = float(p * inv);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return probs[a] > probs[b]; });
        double sum = 0;
        for (int j = 0; j < k; ++j) sum += probs[order[j]];
        for (int j = 0; j < k; ++j) {
            ids[t * k + j] = order[j];
            weights[t * k + j] = float(probs[order[j]] / std::max(sum, 0x1p-14));
        }
    }
    picked.compare("router stable IDs", ids, stream);
    w.compare("router weights", weights, stream, 5e-7);
    src.compare("read-only logits", x, stream);
    expect_invalid([&] { router_top10(src.ptr, 1, experts, 65, picked.ptr, w.ptr, stream); });
}

void test_kv_batch(bool indirect, void* stream) {
    constexpr int tokens = 5, kv = 2, dim = 64, page = 4, stride = kv * dim + 3, ss = 7;
    const QsaShapes s{4, kv, dim, 64, 4, 128, 4, 32, page};
    const std::vector<int32_t> positions{3, 4, 8, 13, 14}, map{2, 0, -1, 1}, other{1, 2, -1, 0};
    std::vector<int32_t> steps(tokens * ss, -1);
    for (int j = 0; j < tokens; ++j) qsa_step_fill(steps.data() + j * ss, positions[j], s);
    const auto a = signal(tokens * stride, .17), b = signal(tokens * stride, .58);
    Bits kp(3 * page * kv * dim + 16, 0xdead), vp(kp), kp2(kp), vp2(kp);
    Buffer k(kp), v(vp), k2(kp2), v2(vp2);
    Buffer table(map), table2(other), state(steps);
    Buffer key(a), value(b);
    const KvHostPools resident{};
    std::vector<QsaAttnPools> p(tokens);
    for (int j = 0; j < tokens; ++j) {
        const bool second = indirect && (j % 2);
        p[j].k_pool = second ? k2.ptr : k.ptr;
        p[j].v_pool = second ? v2.ptr : v.ptr;
        p[j].page_table = second ? table2.ptr : table.ptr;
        const int phys = (second ? other : map)[positions[j] / page];
        if (phys < 0) continue;
        for (int h = 0; h < kv; ++h) {
            const int off = ((phys * kv + h) * page + positions[j] % page) * dim;
            for (int d = 0; d < dim; ++d) {
                (second ? kp2 : kp)[off + d] = f16_from_f32(a[j * stride + h * dim + d]);
                (second ? vp2 : vp)[off + d] = f16_from_f32(b[j * stride + h * dim + d]);
            }
        }
    }
    Buffer pools(p);
    if (indirect) {
        kv_append_fp16_indirect(pools.ptr, state.ptr, ss, key.ptr, value.ptr, stride, tokens, s, stream);
        k2.compare("indirect keys", kp2, stream);
        v2.compare("indirect values", vp2, stream);
    } else {
        kv_append_steps(k.ptr, v.ptr, table.ptr, state.ptr, ss, key.ptr, value.ptr, stride, tokens, s, stream, &resident);
        expect_invalid([&] { kv_append_steps(k.ptr, v.ptr, table.ptr, state.ptr, ss, key.ptr, value.ptr,
                                             kv * dim - 1, tokens, s, stream); });
        KvHostPools spill{};
        spill.k_pool = k2.ptr;
        spill.v_pool = v2.ptr;
        expect_invalid([&] { kv_append_step(k.ptr, v.ptr, table.ptr, state.ptr, key.ptr, value.ptr, s, stream, &spill); });
        Buffer missing{std::vector<int32_t>{-1, 8}};
        kv_gather(k.ptr, v.ptr, table.ptr, missing.ptr, 2, s, k2.ptr, v2.ptr, stream);
        k2.compare("unmapped keys untouched", kp2, stream);
        v2.compare("unmapped values untouched", vp2, stream);
    }
    k.compare("batch keys", kp, stream);
    v.compare("batch values", vp, stream);
    table.compare("read-only batch pages", map, stream);
    state.compare("read-only batch steps", steps, stream);
    key.compare("read-only batch keys", a, stream);
    value.compare("read-only batch values", b, stream);
}

void test_attention(void* stream) {
    // 35 selected cells across a non-identity page table. The last tile has
    // only three cells. Sizes come from the device step, not the capacity.
    constexpr int heads = 4, kv = 2, dim = 256, page = 4, pos = 37, n = 35, cap = 40;
    QsaShapes shape{heads, kv, dim, 64, 4, 128, 4, 32, page};
    std::vector<int32_t> step(kStepCount), table{3, 6, 9, 1, 5, 4, 8, 2, 7, 0}, ids(n);
    qsa_step_fill(step.data(), pos, shape);
    if (step != std::vector<int32_t>{37, 38, 9, 35}) throw std::runtime_error("invalid QSA step");
    std::iota(ids.begin(), ids.end(), 0);
    ids.back() = pos;
    Buffer state(step), pages(table), selected(ids);
    const int size = cap * kv * dim;
    Bits kp(size + 16, 0xbeef), vp(kp), ks(kp), vs(kp);
    for (int i = 0; i < size; ++i) {
        kp[i] = f16_from_f32(float(std::sin(i * 0.15)));
        vp[i] = f16_from_f32(float(std::cos(i * 0.007)));
    }
    Buffer keys(kp), values(vp), key_buf(ks), val_buf(vs);
    const auto a = signal(kv * dim, 0.3, 2), b = signal(kv * dim, 0.92);
    Buffer ka(a), vb(b);
    kv_append(keys.ptr, values.ptr, pages.ptr, 3, ka.ptr, vb.ptr, shape, stream);
    const KvHostPools resident{};
    kv_append_step(keys.ptr, values.ptr, pages.ptr, state.ptr, ka.ptr, vb.ptr, shape, stream, &resident);
    for (int j = 0; j < n; ++j) {
        const int cell = ids[j];
        for (int h = 0; h < kv; ++h) {
            const int base = ((table[cell / page] * kv + h) * page + cell % page) * dim;
            for (int d = 0; d < dim; ++d) {
                if (cell == 3 || cell == pos) {
                    kp[base + d] = f16_from_f32(a[h * dim + d]);
                    vp[base + d] = f16_from_f32(b[h * dim + d]);
                }
                ks[(j * kv + h) * dim + d] = kp[base + d];
                vs[(j * kv + h) * dim + d] = vp[base + d];
            }
        }
    }
    kv_gather_step(keys.ptr, values.ptr, pages.ptr, selected.ptr, state.ptr, cap, shape,
                   key_buf.ptr, val_buf.ptr, stream);
    keys.compare("paged keys", kp, stream);
    values.compare("paged values", vp, stream);
    key_buf.compare("gathered keys", ks, stream);
    val_buf.compare("gathered values", vs, stream);
    const auto q = signal(heads * dim, 0.8, 2.1), full = signal(heads * dim * 2, 0.23, 4);
    Floats result(heads * dim + 8, guard), gated(result), probs(heads * n + 8, guard);
    Buffer query(q), raw(full), out(result), y(gated), w(probs);
    qsa_attend_step(query.ptr, key_buf.ptr, val_buf.ptr, state.ptr, cap, shape, out.ptr, w.ptr, stream);
    qsa_gate_apply_f32(out.ptr, raw.ptr, shape, y.ptr, stream);
    for (int h = 0; h < heads; ++h) {
        const int group = h / (heads / kv);
        std::vector<double> scores(n);
        for (int j = 0; j < n; ++j) {
            for (int d = 0; d < dim; ++d)
                scores[j] += double(q[h * dim + d]) * f32_from_f16(ks[(j * kv + group) * dim + d]);
            scores[j] /= std::sqrt(dim);
        }
        const double peak = *std::max_element(scores.begin(), scores.end());
        for (double& val : scores) val = std::exp(val - peak);
        const double den = std::accumulate(scores.begin(), scores.end(), 0.);
        for (int j = 0; j < n; ++j) probs[h * n + j] = float(scores[j] / den);
        for (int d = 0; d < dim; ++d) {
            double acc = 0;
            for (int j = 0; j < n; ++j) acc += scores[j] * f32_from_f16(vs[(j * kv + group) * dim + d]);
            result[h * dim + d] = float(acc / den);
            gated[h * dim + d] = float(acc / den / (1 + std::exp(-double(full[(2 * h + 1) * dim + d]))));
        }
    }
    w.compare("attention probabilities", probs, stream, 2e-6);
    out.compare("grouped attention", result, stream, 2e-6);
    y.compare("attention gate", gated, stream, 2e-6);
    state.compare("read-only step", step, stream);
    pages.compare("read-only pages", table, stream);
    selected.compare("read-only selection", ids, stream);
    query.compare("read-only queries", q, stream);
    raw.compare("read-only gates", full, stream);

    // A single key must return its value, even with a very large score.
    kv_gather(keys.ptr, values.ptr, pages.ptr, selected.ptr, 1, shape, key_buf.ptr, val_buf.ptr, stream);
    qsa_attend(query.ptr, key_buf.ptr, val_buf.ptr, 1, shape, out.ptr, nullptr, stream);
    Buffer zero{Floats(full.size())};
    Bits rounded(heads * dim + 16, 0xcafe);
    Buffer dst(rounded);
    qsa_gate_apply(out.ptr, zero.ptr, shape, dst.ptr, stream);
    for (int i = 0; i < heads * dim; ++i) {
        result[i] = f32_from_f16(vs[(i / dim / (heads / kv)) * dim + i % dim]);
        rounded[i] = f16_from_f32(result[i] * .5f);
    }
    out.compare("one-cell attention", result, stream);
    dst.compare("attention FP16 gate", rounded, stream);
    qsa_attend(nullptr, nullptr, nullptr, 0, shape, out.ptr, nullptr, stream);
    std::fill_n(result.begin(), heads * dim, 0.f);
    out.compare("empty attention", result, stream);
    expect_invalid([&] { qsa_step_fill(step.data(), INT32_MAX, shape); });
    shape.n_head = 3;
    expect_invalid([&] { qsa_attend(query.ptr, key_buf.ptr, val_buf.ptr, n, shape, out.ptr, nullptr, stream); });
}

std::vector<int32_t> selection(const Floats& scores, int n, int width, int cap) {
    std::vector<int32_t> ids(n);
    std::iota(ids.begin(), ids.end(), 0);
    std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) {
        if (std::isnan(scores[a])) return false;
        return std::isnan(scores[b]) || scores[a] > scores[b];
    });
    ids.resize(width);
    std::sort(ids.begin(), ids.end());
    ids.resize(cap + 8, -7);
    return ids;
}

void test_topk(void* stream) {
    QsaShapes s{24, 2, 256, 64, 4, 128, 4, 2048, 4};
    const auto run = [&](const Floats& scores, bool dynamic) {
        const int n = int(scores.size()), width = std::min<int>(n, s.idx_top_k + 3);
        const int cap = dynamic ? int(s.idx_top_k + 3) : width;
        Buffer x(scores);
        Buffer out{std::vector<int32_t>(cap + 8, -7)};
        std::vector<int32_t> step(kStepCount);
        qsa_step_fill(step.data(), n - 1, s);
        Buffer state(step);
        if (dynamic) {
            topk_512_step(x.ptr, s, cap, state.ptr, out.ptr, stream);
            expect_invalid([&] { topk_512_step(x.ptr, s, cap - 1, state.ptr, out.ptr, stream); });
        } else {
            topk_512(x.ptr, n, s, cap, out.ptr, stream);
            expect_invalid([&] { topk_512(x.ptr, n, s, cap - 1, out.ptr, stream); });
        }
        out.compare("ascending selected IDs", selection(scores, n, width, cap), stream);
        state.compare("read-only top-k step", step, stream);
        x.compare("read-only cell scores", scores, stream);
        expect_invalid([&] { topk_512(x.ptr, kTopkMaxCells + 1, s, cap, out.ptr, stream); });
    };
    run({2.f, -4.f, 1.f}, false);
    Floats repeated(2099);
    for (int j = 0; j < int(repeated.size()); ++j) repeated[j] = float((j / 4 * 19) % 71 - 35);
    repeated.back() = 1e9f;
    run(repeated, true);
    s.idx_top_k = 2;
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    run({-0.f, nan, -inf, 0.f, inf, 3.f, -1.f, 0.f, 2.f, 0.f, -nan}, false);
    run({nan, -inf, 0.f, -nan, nan, -42.f, -2.f}, true);
    s.idx_top_k = 8;
    run(Floats(37, 5.f), true);
    run(signal(11, .87), false);
}

void test_scores(const QsaShapes& s, const Floats& pooled, const Buffer<float>& keys, int n, bool dynamic,
                 void* stream) {
    const int dim = s.idx_dim, heads = s.idx_n_head, block = s.idx_block, full = n / block;
    auto q = signal(heads * dim, .59, .3);
    // Two opposite heads cancel exactly if ReLU is applied after summing heads.
    for (int d = 0; d < dim; ++d) q[dim + d] = -q[d];
    const auto bias = signal(full + 1, .77, 2);
    Floats expected(n + 16, guard);
    Buffer query(q), offsets(bias), out(expected);
    std::vector<int32_t> step(kStepCount);
    qsa_step_fill(step.data(), n - 1, s);
    Buffer state(step);
    if (dynamic)
        qsa_index_step(keys.ptr, query.ptr, nullptr, s, state.ptr, full + 67, out.ptr, stream);
    else
        qsa_index(keys.ptr, full, query.ptr, offsets.ptr, s, n, out.ptr, stream);
    for (int j = 0; j < n; ++j) {
        const int row = j / block;
        double score = dynamic ? 0 : bias[row];
        for (int h = 0; h < heads; ++h) {
            double dot = 0;
            for (int d = 0; d < dim; ++d) dot += double(q[h * dim + d]) * pooled[row * dim + d];
            score += std::max(0., dot);
        }
        expected[j] = float(score) + (row == full ? 1e9f : 0.f);
    }
    out.compare("per-head ReLU and tail scores", expected, stream, 3e-6);
    const int cap = int(s.idx_top_k + block - 1);
    Buffer ids{std::vector<int32_t>(cap + 8, -7)};
    topk_512_step(out.ptr, s, cap, state.ptr, ids.ptr, stream);
    ids.compare("indexer to top-k", selection(expected, n, std::min(cap, n), cap), stream);
    query.compare("read-only index queries", q, stream);
    offsets.compare("read-only bias", bias, stream);
    state.compare("read-only index step", step, stream);
    expect_invalid([&] { qsa_index(keys.ptr, full + 1, query.ptr, nullptr, s, n, out.ptr, stream); });
    expect_invalid([&] { qsa_index_step(keys.ptr, query.ptr, nullptr, s, nullptr, 2, out.ptr, stream); });
}

void test_indexer(void* stream) {
    constexpr int dim = 128, block = 4, rot = 64, count = 9, base = 100;
    const QsaShapes s{24, 2, 256, rot, 4, dim, block, 4, 4};
    const auto raw = signal(count * dim, .71, 1.7), w = signal(dim, .37, .8);
    Floats tail((block - 1) * dim + 8, guard), dead(dim + 8, guard), pooled(3 * dim + 8, guard);
    Floats c((base + count) * rot / 2), sn(c.size());
    RopeScaling sc;
    sc.type = RopeScalingType::YaRN;
    sc.factor = 4;
    sc.ext_factor = 1;
    build_rope_table(rot, sc, base + count, c.data(), sn.data());
    std::vector<int32_t> positions(count), record(8, -1);
    std::iota(positions.begin(), positions.end(), 0);
    Buffer x(raw), gamma(w), history(tail), spare(dead), keys(pooled), cosines(c), sines(sn);
    Buffer pos(positions), start(record);
    const QsaIndexerBuffers b{history.ptr, spare.ptr, keys.ptr, start.ptr};
    auto reference = [&](int first, int len, int angle, float* dst) {
        std::vector<double> mean(dim);
        double ss = 0;
        for (int d = 0; d < dim; ++d) {
            for (int t = first; t < first + len; ++t) mean[d] += raw[t * dim + d];
            mean[d] /= len;
            ss += mean[d] * mean[d];
        }
        for (int d = 0; d < dim; ++d) dst[d] = float(mean[d] * w[d] / std::sqrt(ss / dim + eps));
        for (int i = 0; i < rot / 2; ++i) {
            const int j = angle * rot / 2 + i;
            const double a = dst[i], z = dst[i + rot / 2];
            dst[i] = float(a * c[j] - z * sn[j]);
            dst[i + rot / 2] = float(a * sn[j] + z * c[j]);
        }
    };
    for (int t = 0; t < count; ++t) {
        indexer_key_append(x.ptr + t * dim, pos.ptr + t, base, gamma.ptr, eps, b, s, cosines.ptr, sines.ptr, stream);
        if (!t) {
            reference(0, 1, 0, dead.data());
            std::copy_n(dead.begin(), dim, pooled.begin());
        }
        if (t % block == block - 1) {
            const int first = t + 1 - block;
            record[0] = base + first;
            reference(first, block, record[0], pooled.data() + t / block * dim);
            std::copy_n(dead.begin(), dim, pooled.begin() + (t / block + 1) * dim);
        } else std::copy_n(raw.begin() + t * dim, dim, tail.begin() + t % block * dim);
        if (t == 0 || t == 3 || t == 6 || t == count - 1) {
            history.compare("raw index tail", tail, stream);
            spare.compare("constant spare", dead, stream, 1e-6);
            keys.compare("moving spare and completed rows", pooled, stream, 1e-6);
            start.compare("block first position", record, stream);
            test_scores(s, pooled, keys, t + 1, t != 3, stream);
        }
    }
    x.compare("read-only raw index keys", raw, stream);
    gamma.compare("read-only index weights", w, stream);
    pos.compare("read-only index positions", positions, stream);
    cosines.compare("read-only cosines", c, stream);
    sines.compare("read-only sines", sn, stream);
    expect_invalid([&] { indexer_key_append(x.ptr, pos.ptr, -1, gamma.ptr, eps, b, s, cosines.ptr, sines.ptr, stream); });
    auto bad = s;
    bad.n_rot = 144;
    expect_invalid([&] { indexer_key_append(x.ptr, pos.ptr, base, gamma.ptr, eps, b, bad, cosines.ptr, sines.ptr, stream); });
    const auto many = signal(66 * dim, .78);
    Buffer more(many);
    test_scores(s, many, more, 261, false, stream);
    more.compare("read-only pooled rows", many, stream);
}

void test_fp32(void* stream) {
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
    test_norm(3, 2560, true, true, stream);
    test_norm(3, 8192, true, true, stream);

    scale_inplace(nullptr, 0, 1, stream);
    gdn_l2_norm(nullptr, 0, 128, eps, stream);
    for (int width : {7, 129, 8200})
        expect_invalid([&] { rms_norm_weighted(data.ptr, nullptr, 1, width, eps, stream); });
    expect_invalid([&] { gdn_l2_norm(data.ptr, INT64_MAX, 128, eps, stream); });
    expect_invalid([&] { gdn_gate(src.ptr, nullptr, src.ptr, data.ptr, 1, 48, stream); });
    expect_invalid([&] { f32_to_f16_bulk(data.ptr, reinterpret_cast<uint16_t*>(src.ptr), 24, stream); });
    auto* bits = reinterpret_cast<uint16_t*>(src.ptr);
    auto* codes = reinterpret_cast<uint8_t*>(src.ptr);
    expect_invalid([&] { bf16_gemv_split(bits, bits, data.ptr, 80, 8, 3, stream); });
    expect_invalid([&] { bf16_gemv(bits, bits, data.ptr, 16400, 8, stream); });
    expect_invalid([&] { bf16_gemv(bits, bits, data.ptr, 16, 9, stream); });
    expect_invalid([&] { dequant_s2(codes, src.ptr, data.ptr, INT64_MAX); });
    expect_invalid([&] { embedding_gather(codes, src.ptr, nullptr, 80, 2, -1, 64, data.ptr, stream); });
    expect_invalid([&] { embedding_gather(codes, src.ptr, nullptr, 64, 3, -1, 64, data.ptr, stream); });
    expect_invalid([&] { embedding_gather(codes, src.ptr, nullptr, 64, 8, INT32_MAX, 64, data.ptr, stream); });
    expect_invalid([&] { moe_combine(src.ptr, src.ptr, nullptr, data.ptr, 8, 65, stream); });
    Buffer pos{std::vector<int>{0}};
    expect_invalid([&] { rope_neox_apply(src.ptr, data.ptr, 1, 256, 72, src.ptr, src.ptr, pos.ptr, stream); });
    expect_invalid([&] { build_rope_table(64, 1., 1, x.data(), y.data()); });
    expect_invalid([&] { gdn_conv_step(data.ptr, src.ptr, src.ptr, data.ptr, 8, 3, stream); });
    for (GdnShapes shape : {GdnShapes{136, 4, 8}, {128, 3, 8}, {128, 16, 4104}, {8, 2, 6}})
        expect_invalid([&] { gdn_step(data.ptr, src.ptr, src.ptr, src.ptr, src.ptr, src.ptr, data.ptr, shape, stream); });
}
}  // namespace

int main(int argc, char** argv) {
    const std::string group = argc == 2 ? argv[1] : "all";
    if (argc > 2 || (group != "all" && group != "fp32" && group != "rows" && group != "projection" &&
                     group != "gdn" && group != "quant" && group != "gemv" && group != "attention" && group != "router" &&
                     group != "indexer" && group != "topk" && group != "kv" && group != "shared" && group != "gr" &&
                     group != "scaled" && group != "greedy" && group != "hits"))
        return 2;
    void* stream = nullptr;
    int result = 0;
    try {
#ifndef ASCENDC_CPU_DEBUG
        check(aclInit(nullptr), "aclInit");
        check(aclrtSetDevice(0), "device 0");
        check(aclrtCreateStream(&stream), "create stream");
#endif
        if (group == "all" || group == "fp32") test_fp32(stream);
        if (group == "all" || group == "gr") {
            test_gr(80, 3, 32, stream);
            test_gr(2560, 4, 320, stream);
        }
        if (group == "all" || group == "rows") test_rows(stream);
        if (group == "all" || group == "quant") test_quant(stream);
        if (group == "all" || group == "scaled") for (int n : {32, 640, 2560}) test_scaled(n, stream);
        if (group == "all" || group == "greedy") test_greedy(stream);
        if (group == "all" || group == "hits") test_hits(stream);
        if (group == "all" || group == "gemv") test_gemv(stream);
        if (group == "all" || group == "shared") {
            test_swilu(false, stream);
            test_swilu(true, stream);
            test_shared(stream);
        }
        if (group == "all" || group == "attention") test_attention(stream);
        if (group == "all" || group == "kv") {
            test_kv_batch(false, stream);
            test_kv_batch(true, stream);
        }
        if (group == "all" || group == "indexer") test_indexer(stream);
        if (group == "all" || group == "topk") test_topk(stream);
        if (group == "all" || group == "router") {
            test_router(4, 512, 10, stream);
            test_router(3, 32, 3, stream);
            test_router(4, 2048, 10, stream);
        }
        if (group == "all" || group == "projection") {
            test_conversion(stream);
            test_projection(80, 72, stream);
            test_projection(320, 72, stream);
            test_projection(2560, 48, stream);
            test_projection(8192, 8, stream);
        }
        if (group == "all" || group == "gdn") {
            test_conv(10240, stream);
            test_conv(264, stream);
            test_gdn(24, 4, 16, stream);
            test_gdn(128, 16, 48, stream);
        }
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
