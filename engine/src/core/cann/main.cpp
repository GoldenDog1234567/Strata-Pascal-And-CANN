#include "strata/core/cann_decode.hpp"
#include "strata/core/geometry.hpp"

#include <charconv>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
int number(std::string_view text) {
    int value;
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end || value < 0)
        throw std::invalid_argument("expected a non-negative decimal integer");
    return value;
}
}  // namespace

int main(int argc, char** argv) try {
    using namespace strata::core;
    if (argc < 3) {
        std::fprintf(stderr, "usage: strata-cann-decode PACK [--device N] [--context N] [--slots N] "
                             "[--cache-per-layer N] [--max-new N] [--eos ID] [--stats] TOKEN_ID...\n");
        return 2;
    }
    cann::Options options;
    int limit = 1, eos = -1;
    bool stats = false;
    std::vector<int> prompt;
    for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--stats") { stats = true; continue; }
        if (arg.substr(0, 2) != "--") { prompt.push_back(number(arg)); continue; }
        if (++i == argc) throw std::invalid_argument("missing option value");
        const int n = number(argv[i]);
        if (arg == "--device") options.device = n;
        else if (arg == "--slots") options.expert_slots = n;
        else if (arg == "--cache-per-layer") options.cache_per_layer = n;
        else if (arg == "--context") options.context = n;
        else if (arg == "--max-new") limit = n;
        else if (arg == "--eos") eos = n;
        else throw std::invalid_argument("unknown option");
    }
    if (prompt.empty() || !limit || eos >= kCompiledGeometry.n_vocab || prompt.size() + limit - 1 > size_t(options.context))
        throw std::invalid_argument("expected a prompt, valid EOS and a positive generation length within context");
    for (int id : prompt) if (id >= kCompiledGeometry.n_vocab) throw std::out_of_range("prompt ID outside vocabulary");
    cann::Decoder decoder(argv[1], options);
    std::fprintf(stderr, "CANN: %llu device bytes, %d expert slots\n",
                 static_cast<unsigned long long>(decoder.device_bytes()), options.expert_slots);
    for (size_t i = 0; i + 1 < prompt.size(); ++i) decoder.step(prompt[i], false);
    int token = prompt.back();
    using Clock = std::chrono::steady_clock;
    Clock::time_point start;
    cann::ExpertStats before;
    int generated = 0;
    for (int i = 0; i < limit; ++i) {
        token = decoder.step(token);
        ++generated;
        std::printf("%d\n", token);
        std::fflush(stdout);
        if (stats && i == 0) {
            before = decoder.expert_stats();
            start = Clock::now();
        }
        if (token == eos) break;
    }
    if (stats && generated > 1) {
        const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
        const auto after = decoder.expert_stats();
        const int steps = generated - 1;
        std::fprintf(stderr, "CANN decode after first token: steps=%d seconds=%.6f tok/s=%.3f ms/token=%.3f "
                             "cache_hits=%llu uploaded_experts=%llu upload_bytes=%llu\n",
                     steps, seconds, steps / seconds, seconds * 1000.0 / steps,
                     static_cast<unsigned long long>(after.cache_hits - before.cache_hits),
                     static_cast<unsigned long long>(after.uploads - before.uploads),
                     static_cast<unsigned long long>(after.upload_bytes - before.upload_bytes));
    } else if (stats) {
        std::fprintf(stderr, "CANN: no decode steps after first token; need at least two generated tokens\n");
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "strata-cann-decode: %s\n", e.what());
    return 1;
}
