#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>

namespace strata::core::cann {

struct Options {
    int device = 0;
    int context = 2048;
    int expert_slots = 10; // first N routes on device, remaining routes on CPU
    int cache_per_layer = 0; // 0 streams weights; otherwise keep N experts per layer
};

struct ExpertStats {
    uint64_t cache_hits = 0;
    uint64_t uploads = 0;
    uint64_t upload_bytes = 0;
};

// Single-owner Flash-Next session. Input and output are vocabulary IDs.
// A cancelled/failed partial step must be reset before the next request.
class Decoder {
public:
    explicit Decoder(const std::string& pack, Options options = {});
    ~Decoder();
    Decoder(const Decoder&) = delete;
    Decoder& operator=(const Decoder&) = delete;
    void reset();
    int position() const;
    uint64_t device_bytes() const;
    ExpertStats expert_stats() const;
    // Pass predict=false for non-final prompt tokens (returns -1). Optional
    // logits is a host buffer of n_vocab floats, filled on prediction only.
    int step(int token, bool predict = true, float* logits = nullptr, const std::atomic_bool* cancel = nullptr);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::core::cann
