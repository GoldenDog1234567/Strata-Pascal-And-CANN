// src/kernels/ple_iq4nl_dequant_test.cpp - STRATA_PLE_COMPACT: ple_iq4nl_dequant (raw IQ4_NL PLE rows to floats on the
// device) against iq4nl_dequant_row (the host decode the prompt path used before), bit for bit.  Synthetic bytes, no model.
//
//   - all 65,536 fp16 scale patterns in every block position, with random codes (two NaN outputs compare equal);
//   - rows of random bytes;
//   - the row the table gives for an index past its end (scale 0, code 8 in every nibble: +0.0f, what PleTable::read_row
//     writes for such a row);
//   - an odd row count (not a multiple of the 256-thread block).
// Exit 77 without a CUDA device.
#include "strata/artifact/dequant.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#if defined(STRATA_Q4_PLE_BATCH_BUILD) && defined(STRATA_EXPERIMENTAL_SM60) && defined(__linux__) && !defined(STRATA_USE_HIP)
#include <sys/mman.h>
#include <unistd.h>
#include <cstdlib>
#endif

namespace {
using namespace strata::kernels;

#if defined(STRATA_Q4_PLE_BATCH_BUILD) && defined(STRATA_EXPERIMENTAL_SM60) && defined(__linux__) && !defined(STRATA_USE_HIP)
// A 1 MiB prefix ends part way through a row. Exercise both sides of that cut, including
// duplicate and out-of-range rows, through the compact, split and decoded interfaces.
int check_mapped_cache() {
    constexpr uint32_t cut = (1u << 20) / PLE_ROW_BYTES, rows = cut + 2;
    std::vector<uint8_t> gguf;
    auto append = [&](auto value) {
        const auto* p = reinterpret_cast<const uint8_t*>(&value);
        gguf.insert(gguf.end(), p, p + sizeof(value));
    };
    const std::string name = "per_layer_token_embd.weight";
    append(uint32_t{0x46554747}); append(uint32_t{3}); append(uint64_t{1}); append(uint64_t{0});
    append(uint64_t{name.size()}); gguf.insert(gguf.end(), name.begin(), name.end());
    append(uint32_t{2}); append(uint64_t{PLE_HEAD_DIM}); append(uint64_t{rows});
    append(uint32_t{20}); append(uint64_t{0});
    gguf.resize((gguf.size() + 31) & ~size_t{31});
    for (uint32_t r = 0; r < rows; ++r) {
        for (int b = 0; b < PLE_HEAD_DIM / 32; ++b) {
            append(uint16_t{0x3c00});
            for (int j = 0; j < 16; ++j) append(uint8_t(r + 17 * b + j));
        }
    }
    const int fd = memfd_create("ple-test", MFD_CLOEXEC);
    if (fd < 0) return 1;
    PleIoOptions io;
    io.mode = PleIo::Mmap;
    PleTable table;
    std::string err;
    const bool opened = write(fd, gguf.data(), gguf.size()) == (ssize_t) gguf.size() &&
                        table.open("/proc/self/fd/" + std::to_string(fd), err, io);
    close(fd);
    if (!opened) return 1;
    const uint32_t ids[PLE_N_HEADS] = {0, 1, 55, 56, cut - 1, cut, cut + 1, rows, UINT32_MAX, cut - 1};
    std::vector<uint8_t> raw(PLE_N_HEADS * PLE_ROW_BYTES), test(raw.size());
    std::vector<float> ref(NG_N_EMBD), out(ref.size());
    if (!table.gather_raw_iq4nl(ids, 1, raw.data()) || !table.gather_batch(ids, 1, ref.data(), err)) return 1;
    if (setenv("STRATA_PASCAL_PLE_VRAM_MIB", "1", 1) || setenv("STRATA_PASCAL_PLE_WARM_MIB", "1", 1)) return 1;
    // With a second sm_61 this tests the device copy; with a lone card it tests mmap fallback.
    table.warm_pascal_cache(0, []() -> uint64_t { return 4ull << 30; });
    table.prefetch_rows(ids);
    if (!table.issue(ids) || !table.collect(out.data(), err) || std::memcmp(out.data(), ref.data(), out.size() * 4)) return 1;
    if (!table.gather_raw_iq4nl(ids, 1, test.data()) || test != raw) return 1;
    std::memset(test.data(), 0xff, test.size());
    if (!table.issue_batch_raw(ids, 1, test.data()) || !table.collect_batch_raw(err) || test != raw) return 1;
    int current = -1;
    return cudaGetDevice(&current) == cudaSuccess && current == 0 ? 0 : 1;
}
#endif

int check(const std::vector<uint8_t>& raw, int64_t rows, const char* what) {
    float* dout = nullptr;
    uint8_t* draw = nullptr;
    if (cudaMalloc((void**) &dout, (size_t) rows * PLE_HEAD_DIM * 4) != cudaSuccess ||
        cudaMalloc((void**) &draw, raw.size()) != cudaSuccess ||
        cudaMemcpy(draw, raw.data(), raw.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
        std::printf("CUDA setup failed for %s\n", what);
        return 1;
    }
    cudaMemset(dout, 0xff, (size_t) rows * PLE_HEAD_DIM * 4);
    ple_iq4nl_dequant(draw, rows, dout, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess) { std::printf("CUDA error for %s: %s\n", what, cudaGetErrorString(cudaGetLastError())); return 1; }
    std::vector<float> got((size_t) rows * PLE_HEAD_DIM), want(got.size());
    cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost);
    cudaFree(dout);
    cudaFree(draw);
    for (int64_t r = 0; r < rows; ++r) iq4nl_dequant_row(raw.data() + (size_t) r * PLE_ROW_BYTES, want.data() + (size_t) r * PLE_HEAD_DIM);
    long long diff = 0, first = -1;
    for (size_t i = 0; i < got.size(); ++i) {
        uint32_t a, b;
        std::memcpy(&a, &got[i], 4);
        std::memcpy(&b, &want[i], 4);
        if (std::isnan(got[i]) && std::isnan(want[i])) continue;   // a NaN scale: any payload is a NaN
        if (a != b) { if (first < 0) first = (long long) i; ++diff; }
    }
    std::printf("  %-52s %lld rows: %s\n", what, (long long) rows, diff ? "*** DIFFERS ***" : "bitwise equal");
    if (diff) std::printf("      %lld values differ, first at %lld\n", diff, first);
    return diff ? 1 : 0;
}

int check_q8_0(const std::vector<uint8_t>& raw, int64_t rows, const char* what) {
    float* dout = nullptr;
    uint8_t* draw = nullptr;
    if (cudaMalloc((void**) &dout, (size_t) rows * PLE_HEAD_DIM * 4) != cudaSuccess ||
        cudaMalloc((void**) &draw, raw.size()) != cudaSuccess ||
        cudaMemcpy(draw, raw.data(), raw.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
        std::printf("CUDA setup failed for %s\n", what);
        return 1;
    }
    cudaMemset(dout, 0xff, (size_t) rows * PLE_HEAD_DIM * 4);
    ple_q8_0_dequant(draw, rows, dout, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess) { std::printf("CUDA error for %s: %s\n", what, cudaGetErrorString(cudaGetLastError())); return 1; }
    std::vector<float> got((size_t) rows * PLE_HEAD_DIM), want(got.size());
    cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost);
    cudaFree(dout);
    cudaFree(draw);
    for (int64_t r = 0; r < rows; ++r) {
        for (int b = 0; b < PLE_HEAD_DIM / 32; ++b) {
            strata::dequantize_q8_0(raw.data() + (size_t) r * PLE_ROW_BYTES_Q8_0 + (size_t) b * 34,
                                    want.data() + (size_t) r * PLE_HEAD_DIM + (size_t) b * 32);
        }
    }
    long long diff = 0, first = -1;
    for (size_t i = 0; i < got.size(); ++i) {
        uint32_t a, b;
        std::memcpy(&a, &got[i], 4);
        std::memcpy(&b, &want[i], 4);
        if (std::isnan(got[i]) && std::isnan(want[i])) continue;
        if (a != b) { if (first < 0) first = (long long) i; ++diff; }
    }
    std::printf("  %-52s %lld rows: %s\n", what, (long long) rows, diff ? "*** DIFFERS ***" : "bitwise equal");
    if (diff) std::printf("      %lld values differ, first at %lld\n", diff, first);
    return diff ? 1 : 0;
}

// BF16 rows: the device result against bf16_dequant_row, bit for bit (NaN payloads included: the widening keeps them)
int check_bf16(const std::vector<uint8_t>& raw, int64_t rows, const char* what) {
    float* dout = nullptr;
    uint8_t* draw = nullptr;
    if (cudaMalloc((void**) &dout, (size_t) rows * PLE_HEAD_DIM * 4) != cudaSuccess ||
        cudaMalloc((void**) &draw, raw.size()) != cudaSuccess ||
        cudaMemcpy(draw, raw.data(), raw.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
        std::printf("CUDA setup failed for %s\n", what);
        return 1;
    }
    cudaMemset(dout, 0xff, (size_t) rows * PLE_HEAD_DIM * 4);
    ple_bf16_dequant(draw, rows, dout, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess) { std::printf("CUDA error for %s: %s\n", what, cudaGetErrorString(cudaGetLastError())); return 1; }
    std::vector<float> got((size_t) rows * PLE_HEAD_DIM), want(got.size());
    cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost);
    cudaFree(dout);
    cudaFree(draw);
    for (int64_t r = 0; r < rows; ++r) bf16_dequant_row(raw.data() + (size_t) r * PLE_ROW_BYTES_BF16, want.data() + (size_t) r * PLE_HEAD_DIM);
    long long diff = 0, first = -1;
    for (size_t i = 0; i < got.size(); ++i) {
        uint32_t a, b;
        std::memcpy(&a, &got[i], 4);
        std::memcpy(&b, &want[i], 4);
        if (a != b) { if (first < 0) first = (long long) i; ++diff; }
    }
    std::printf("  %-52s %lld rows: %s\n", what, (long long) rows, diff ? "*** DIFFERS ***" : "bitwise equal");
    if (diff) std::printf("      %lld values differ, first at %lld\n", diff, first);
    return diff ? 1 : 0;
}
}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) { std::printf("no CUDA device (skipped)\n"); return 77; }
    int bad = 0;
    std::mt19937 rng(20261026u);
    {   // Each block position visits every scale once. Shift the columns so adjacent blocks have different scales.
        constexpr int64_t rows = 1LL << 16;
        constexpr int blocks_per_row = PLE_HEAD_DIM / 32;
        std::vector<uint8_t> raw((size_t) rows * PLE_ROW_BYTES);
        for (auto& b : raw) b = (uint8_t) (rng() & 0xff);
        for (int64_t r = 0; r < rows; ++r)
            for (int b = 0; b < blocks_per_row; ++b) {
                const uint16_t h = (uint16_t) (r + b * (rows / blocks_per_row));
                std::memcpy(&raw[(size_t) r * PLE_ROW_BYTES + (size_t) b * 18], &h, 2);
            }
        bad += check(raw, rows, "every fp16 scale in each block, random codes");
    }
    {   // random rows
        const int64_t rows = 4096 + 37;
        std::vector<uint8_t> raw((size_t) rows * PLE_ROW_BYTES);
        for (auto& b : raw) b = (uint8_t) (rng() & 0xff);
        bad += check(raw, rows, "random bytes (odd row count)");
    }
    {   // the out-of-table row of PleTable::gather_raw_iq4nl
        const int64_t rows = 16;
        std::vector<uint8_t> raw((size_t) rows * PLE_ROW_BYTES);
        for (int64_t r = 0; r < rows; ++r)
            for (int b = 0; b < PLE_HEAD_DIM / 32; ++b) {
                uint8_t* blk = &raw[(size_t) r * PLE_ROW_BYTES + (size_t) b * 18];
                std::memset(blk, 0, 2);
                std::memset(blk + 2, 0x88, 16);
            }
        bad += check(raw, rows, "out-of-table row (scale 0, code 8)");
        // and it is +0.0f, not -0.0f, on both sides
        std::vector<float> want(PLE_HEAD_DIM);
        iq4nl_dequant_row(raw.data(), want.data());
        for (float v : want) {
            uint32_t a;
            std::memcpy(&a, &v, 4);
            if (a != 0) { std::printf("  *** the out-of-table row does not decode to +0.0f\n"); ++bad; break; }
        }
    }
    {   // Q8_0: all 65,536 fp16 scale patterns
        const int blocks_per_row = PLE_HEAD_DIM / 32;
        const int64_t rows = (65536 + blocks_per_row - 1) / blocks_per_row;
        std::vector<uint8_t> raw((size_t) rows * PLE_ROW_BYTES_Q8_0);
        for (auto& b : raw) b = (uint8_t) (rng() & 0xff);
        uint32_t d = 0;
        for (int64_t r = 0; r < rows; ++r)
            for (int b = 0; b < blocks_per_row; ++b, ++d) {
                const uint16_t h = (uint16_t) (d & 0xffff);
                std::memcpy(&raw[(size_t) r * PLE_ROW_BYTES_Q8_0 + (size_t) b * 34], &h, 2);
            }
        bad += check_q8_0(raw, rows, "Q8_0 every fp16 scale pattern, random codes");
    }
    {   // Q8_0: random rows (odd count)
        const int64_t rows = 4096 + 37;
        std::vector<uint8_t> raw((size_t) rows * PLE_ROW_BYTES_Q8_0);
        for (auto& b : raw) b = (uint8_t) (rng() & 0xff);
        bad += check_q8_0(raw, rows, "Q8_0 random bytes (odd row count)");
    }
    {   // Q8_0: out-of-table row (zero-filled -> +0.0f)
        const int64_t rows = 16;
        std::vector<uint8_t> raw((size_t) rows * PLE_ROW_BYTES_Q8_0, 0);
        bad += check_q8_0(raw, rows, "Q8_0 out-of-table row (zero-filled)");
        std::vector<float> want(PLE_HEAD_DIM);
        for (int b = 0; b < PLE_HEAD_DIM / 32; ++b)
            strata::dequantize_q8_0(raw.data() + (size_t) b * 34, want.data() + (size_t) b * 32);
        for (float v : want) {
            uint32_t a;
            std::memcpy(&a, &v, 4);
            if (a != 0) { std::printf("  *** the Q8_0 out-of-table row does not decode to +0.0f\n"); ++bad; break; }
        }
    }
    {   // BF16: every one of the 65,536 bit patterns (409.6 rows of 160 values: 410 rows, the last padded with random bits)
        const int64_t rows = (65536 + PLE_HEAD_DIM - 1) / PLE_HEAD_DIM;
        std::vector<uint8_t> raw((size_t) rows * PLE_ROW_BYTES_BF16);
        for (auto& b : raw) b = (uint8_t) (rng() & 0xff);
        for (uint32_t v = 0; v < 65536; ++v) {
            raw[2 * (size_t) v] = (uint8_t) (v & 0xff);
            raw[2 * (size_t) v + 1] = (uint8_t) (v >> 8);
        }
        bad += check_bf16(raw, rows, "BF16 every bit pattern");
    }
    {   // BF16: random rows (odd count)
        const int64_t rows = 4096 + 37;
        std::vector<uint8_t> raw((size_t) rows * PLE_ROW_BYTES_BF16);
        for (auto& b : raw) b = (uint8_t) (rng() & 0xff);
        bad += check_bf16(raw, rows, "BF16 random bytes (odd row count)");
    }
    {   // BF16: out-of-table row (zero-filled -> +0.0f)
        const int64_t rows = 16;
        std::vector<uint8_t> raw((size_t) rows * PLE_ROW_BYTES_BF16, 0);
        bad += check_bf16(raw, rows, "BF16 out-of-table row (zero-filled)");
        std::vector<float> want(PLE_HEAD_DIM);
        bf16_dequant_row(raw.data(), want.data());
        for (float v : want) {
            uint32_t a;
            std::memcpy(&a, &v, 4);
            if (a != 0) { std::printf("  *** the BF16 out-of-table row does not decode to +0.0f\n"); ++bad; break; }
        }
    }
#if defined(STRATA_Q4_PLE_BATCH_BUILD) && defined(STRATA_EXPERIMENTAL_SM60) && defined(__linux__) && !defined(STRATA_USE_HIP)
    bad += check_mapped_cache();
#endif
    std::printf("ple_iq4nl_dequant_test: %s\n", bad ? "FAILED" : "OK");
    return bad ? 1 : 0;
}
