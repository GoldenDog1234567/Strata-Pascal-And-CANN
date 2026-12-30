#pragma once

#include "model.hpp"
#include "runtime.hpp"
#include "strata/artifact/pack_file.hpp"
#include "strata/core/cann_decode.hpp"
#include "strata/kernels/gr.hpp"

namespace strata::core::cann {

struct State {
    float *history, *recurrent;
    uint16_t *keys, *values;
    kernels::QsaIndexerBuffers index;
};

struct Session {
    Session(const std::string& pack, const Options& options, const ModelGeometry& geometry);
    ~Session();
    void reset();
    int step(int token, bool predict, float* logits, const std::atomic_bool* cancel);

    Runtime rt;
    const ModelGeometry g;
    const kernels::GrShapes gr;
    const kernels::QsaShapes qsa;
    const int context, slots, cache_per_layer, cap;
    const size_t blob_bytes;
    size_t state_bytes = 0, device_bytes = 0;
    int pos = 0;
    bool dirty = false;
    std::unique_ptr<Allocation> weights, memory, staging;
    std::unique_ptr<PackFile> experts;
    Model model;
    std::vector<State> states;
    kernels::GrWorkspace workspace;
    float *r, *mixed, *inject, *block, *cosines, *sines, *logits;
    int *step_dev, *positions, *pages, *token_id;
    uint8_t *x0, *xk, *x_scaled, *arena;
    uint16_t *bf16, *keys, *values;
    float *conv, *hidden, *z, *alpha, *beta, *decay, *raw, *full, *q, *k, *v, *iq, *scores, *attn;
    float *router, *prob, *shared, *shared_scratch, *parts, *hits, *scales;
    int *selected, *ids, *resident, *slot, *dst, *count;
    void* scratch;
    std::vector<int> host_ids, host_resident, host_positions;
    // Cache keys include the layer. The device sees absolute slot numbers.
    std::vector<int> cache_ids, cache_age, host_slots;
    ExpertStats stats;
    std::vector<float> host_parts, host_input, host_mid, host_scale;
    std::vector<uint8_t> host_q8;

private:
    size_t layout(void* base);
    void mix(const Mixer& w);
    void prepare(const Matrix& a, const Matrix& b, const Matrix* c = nullptr);
    void project(const Matrix& m, float* out);
    void output(const Matrix& m, const float* x);
    void gdn_layer(const Layer& w, State& state);
    void qsa_layer(const Layer& w, State& state);
    void moe(const Layer& w, int layer);
    void read_expert(int layer, int rank, uint8_t* blob);
    void stage_cached(int layer);
    void cpu_expert(const uint8_t* blob, float* target);
};

}  // namespace strata::core::cann
