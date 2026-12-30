#include "session.hpp"
#include "../../kernels/cann/s2.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/gdn.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/shared_expert.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <numeric>

namespace strata::core::cann {
using namespace kernels;
namespace {
struct Cursor {
    uint8_t* base;
    size_t used = 0;
    template <class T> T* take(size_t n) {
        if (used > SIZE_MAX - 63 || n > (SIZE_MAX - used - 63) / sizeof(T))
            throw std::overflow_error("CANN: device arena size overflow");
        auto* p = base ? reinterpret_cast<T*>(base + used) : nullptr;
        used += (n * sizeof(T) + 63) & ~size_t(63);
        return p;
    }
};
}  // namespace

size_t Session::layout(void* base) {
    Cursor c{static_cast<uint8_t*>(base)};
    const int n = g.n_embd, h = g.ssm_v_heads, dim = g.ssm_state_size, kv = g.head_dim * g.n_head_kv;
    const int p = (context + qsa.page_size - 1) / qsa.page_size;
    const int qdim = g.n_head * g.head_dim, routes = g.n_expert_used;
    for (int l = 0; l < g.n_layers; ++l) {
        auto& st = states[l];
        if (is_qsa_layer(g, l)) {
            st.keys = c.take<uint16_t>(p * qsa.page_size * kv);
            st.values = c.take<uint16_t>(p * qsa.page_size * kv);
            st.index.tail = c.take<float>((g.idx_block - 1) * g.idx_key_dim);
            st.index.dead = c.take<float>(g.idx_key_dim);
            st.index.pooled = c.take<float>((context / g.idx_block + 2) * g.idx_key_dim);
            st.index.block_pos = c.take<int>(1);
        } else {
            st.history = c.take<float>(g.ssm_conv_channels * (g.ssm_d_conv - 1));
            st.recurrent = c.take<float>(dim * h * dim);
        }
    }
    state_bytes = c.used;
    pages = c.take<int>(p);
    positions = c.take<int>(g.n_head);
    step_dev = c.take<int>(kStepCount);
    cosines = c.take<float>(context * g.n_rot / 2);
    sines = c.take<float>(context * g.n_rot / 2);
    gr_workspace_init(gr, c.take<uint8_t>(gr_workspace_bytes(gr)), workspace);
    r = c.take<float>(g.hc_dim());
    mixed = c.take<float>(n);
    inject = c.take<float>(g.hc);
    block = c.take<float>(n);
    const auto widest = std::max({g.n_embd, g.ssm_value_dim, int64_t(qdim)});
    x0 = c.take<uint8_t>(widest / 32 * 34);
    xk = c.take<uint8_t>(widest / 256 * 292);
    bf16 = c.take<uint16_t>(n);
    conv = c.take<float>(g.ssm_conv_channels);
    hidden = c.take<float>(g.ssm_conv_channels);
    z = c.take<float>(g.ssm_value_dim);
    alpha = c.take<float>(h);
    beta = c.take<float>(h);
    decay = c.take<float>(h);
    raw = c.take<float>(g.idx_key_dim);
    iq = c.take<float>(g.idx_key_dim * g.idx_q_heads);
    full = c.take<float>(2 * qdim);
    q = c.take<float>(qdim);
    k = c.take<float>(kv);
    v = c.take<float>(kv);
    keys = c.take<uint16_t>(kv * cap);
    values = c.take<uint16_t>(kv * cap);
    scores = c.take<float>((context / g.idx_block + 2) * g.idx_block);
    selected = c.take<int>(cap);
    attn = c.take<float>(qdim);
    router = c.take<float>(g.n_expert);
    ids = c.take<int>(routes);
    prob = c.take<float>(routes);
    shared = c.take<float>(n);
    shared_scratch = c.take<float>(shared_expert_scratch_bytes(g.n_ff) / sizeof(float));
    x_scaled = c.take<uint8_t>(n / 32 * 34);
    scales = c.take<float>(n / 32);
    resident = cache_per_layer ? nullptr : c.take<int>(g.n_expert);
    slot = c.take<int>(routes);
    dst = c.take<int>(routes);
    count = cache_per_layer ? nullptr : c.take<int>(1);
    parts = c.take<float>(routes * n);
    hits = cache_per_layer ? nullptr : c.take<float>(routes * n);
    scratch = slots ? c.take<uint8_t>(moe_hit_grouped_scratch_bytes(routes, n, g.n_ff)) : nullptr;
    const size_t capacity = cache_per_layer ? size_t(cache_per_layer) * g.n_layers : slots;
    arena = c.take<uint8_t>(capacity * blob_bytes);
    logits = c.take<float>(g.n_vocab);
    token_id = c.take<int>(1);
    return c.used;
}

Session::Session(const std::string& pack, const Options& options, const ModelGeometry& geometry)
    : rt(options.device), g(geometry), gr{g.n_embd, g.hc, g.hc_lr}, qsa(qsa_shapes(g)),
      context(options.context), slots(options.expert_slots), cache_per_layer(options.cache_per_layer),
      cap(qsa_selection_width(kTopkMaxCells, qsa)),
      blob_bytes(CannS2{int(g.n_embd), int(g.n_ff)}.bytes()) {
    if (context <= 0 || context > kTopkMaxCells || slots < 0 || slots > g.n_expert_used)
        throw std::invalid_argument("CANN: context must be 1..32768 and slots 0..top-k");
    if (cache_per_layer && (!slots || cache_per_layer < slots || cache_per_layer > g.n_expert))
        throw std::invalid_argument("CANN: cache-per-layer requires 1 <= slots <= cache-per-layer <= experts");
    if (std::filesystem::exists(pack + "/native_experts.txt"))
        throw std::invalid_argument("CANN: expected a standard Q2_0 pack, not native experts");
    uint64_t pool = 0;
    std::string error;
    if (!WeightTable::pool_bytes(pack, pool, error)) throw std::runtime_error(error);
    experts = PackFile::open(pack + "/experts.bin", error);
    if (!experts) throw std::runtime_error(error);
    if (experts->size() != blob_bytes * g.n_layers * g.n_expert)
        throw std::runtime_error("CANN: experts.bin does not match the Q2_0 layer/slot layout");
    states.resize(g.n_layers);
    const auto bytes = layout(nullptr);
    if (pool > SIZE_MAX - bytes) throw std::overflow_error("CANN: model size overflow");
    device_bytes = bytes + pool;
    rt.check_budget(device_bytes);
    weights = std::make_unique<Allocation>(pool);
    WeightTable table;
    if (!table.load(pack, weights->data(), pool, error)) throw std::runtime_error(error);
    model.bind(table, g);
    memory = std::make_unique<Allocation>(bytes);
    layout(memory->data());
    staging = std::make_unique<Allocation>(blob_bytes * (cache_per_layer ? slots : 1), true);
    host_ids.resize(g.n_expert_used);
    if (cache_per_layer) {
        cache_ids.resize(g.n_layers * cache_per_layer);
        cache_age.resize(cache_ids.size());
        host_slots.resize(slots);
        std::iota(host_slots.begin(), host_slots.end(), 0);
        upload(dst, host_slots.data(), slots * sizeof(int));
    } else host_resident.resize(g.n_expert);
    host_positions.resize(g.n_head);
    host_parts.resize(g.n_expert_used * g.n_embd);
    host_mid.resize(g.n_ff);
    host_input.resize(g.n_embd);
    host_scale.resize(g.n_embd / 32);
    host_q8.resize(g.n_embd / 32 * 34);
    std::vector<int> map((context + qsa.page_size - 1) / qsa.page_size);
    std::iota(map.begin(), map.end(), 0);
    upload(pages, map.data(), map.size() * sizeof(int));
    std::vector<float> cos(context * g.n_rot / 2), sin(cos.size());
    build_rope_table(g.n_rot, qsa_freq_base(), context, cos.data(), sin.data());
    upload(cosines, cos.data(), cos.size() * sizeof(float));
    upload(sines, sin.data(), sin.size() * sizeof(float));
    reset();
}

Session::~Session() { rt.drain(); }

void Session::reset() {
    rt.activate();
    rt.wait();
    memory->zero(state_bytes);
    std::fill(cache_ids.begin(), cache_ids.end(), -1);
    std::fill(cache_age.begin(), cache_age.end(), 0);
    stats = {};
    pos = 0;
    dirty = false;
}

void Session::mix(const Mixer& w) {
    gr_read(r, w.norm, w.down, w.up, w.inject, g.rms_eps, gr, workspace, mixed, inject, rt.stream());
}

void Session::prepare(const Matrix& a, const Matrix& b, const Matrix* c) {
    // The projections sharing this input can request different Q8 layouts.
    // BF16 is always consumed by the router, GDN gates or indexer key.
    bool small = true, large = true;
#ifdef STRATA_CANN_TILED_GEMV
    small = !a.form.act_kind || !b.form.act_kind || (c && !c->form.act_kind);
    large = a.form.act_kind || b.form.act_kind || (c && c->form.act_kind);
#endif
    quantize_act_images(mixed, g.n_embd, small ? x0 : nullptr, large ? xk : nullptr, bf16, rt.stream());
}

void Session::project(const Matrix& m, float* out) {
    if (m.form.act_kind)
        s_gemv_q8k_split(xk, m.codes, m.scales, m.offsets, out, m.width, m.rows, m.form, rt.stream());
    else s_gemv_q8_0_split(x0, m.codes, m.scales, m.offsets, out, m.width, m.rows, m.form, rt.stream());
}

void Session::output(const Matrix& m, const float* x) {
    if (m.form.act_kind) quantize_q8_K(x, xk, m.width, rt.stream());
    else quantize_q8_0(x, x0, m.width, rt.stream());
    project(m, block);
}

void Session::gdn_layer(const Layer& w, State& st) {
    auto stream = rt.stream();
    const int dim = g.ssm_state_size, h = g.ssm_v_heads, qk = g.ssm_k_heads * dim;
    project(w.qkv, conv);
    gdn_conv_step(st.history, conv, w.conv, hidden, g.ssm_conv_channels, g.ssm_d_conv, stream);
    silu_inplace(hidden, g.ssm_conv_channels, stream);
    gdn_l2_norm(hidden, 2 * g.ssm_k_heads, dim, g.rms_eps, stream);
    scale_inplace(hidden, qk, 1.f / std::sqrt(float(dim)), stream);
    bf16_gemv_pair(bf16, w.alpha, alpha, h, w.beta, beta, h, g.n_embd, stream);
    gdn_beta_gate(beta, h, stream);
    gdn_gate(alpha, w.dt, w.a, decay, 1, h, stream);
    gdn_step(st.recurrent, hidden, hidden + qk, hidden + 2 * qk, decay, beta, conv,
             {dim, g.ssm_k_heads, h}, stream);
    project(w.z, z);
    gdn_out_norm(conv, z, w.norm, hidden, h, dim, g.rms_eps, stream);
    output(w.output, hidden);
}

void Session::qsa_layer(const Layer& w, State& st) {
    auto stream = rt.stream();
    auto rotate = [&](float* data, const float* norm, int heads, int dim) {
        rms_norm_weighted(data, norm, heads, dim, g.rms_eps, stream);
        rope_neox_apply(data, data, heads, dim, g.n_rot, cosines, sines, positions, stream);
    };
    bool score = true;
#ifdef STRATA_CANN_TILED_GEMV
    // Top-k returns the identity sequence while all cells fit. Always
    // append the key: later queries still need these pooled blocks.
    score = pos >= cap;
#endif
    bf16_gemv_pair(bf16, w.index_k, raw, g.idx_key_dim, w.index_q, iq, score ? g.idx_key_dim * g.idx_q_heads : 0,
                   g.n_embd, stream);
    project(w.k, k);
    project(w.v, v);
    rotate(k, w.kn, g.n_head_kv, g.head_dim);
    kv_append_step(st.keys, st.values, pages, step_dev, k, v, qsa, stream);
    indexer_key_append(raw, positions, 0, w.ikn, g.rms_eps, st.index, qsa, cosines, sines, stream);
    project(w.q, full);
    rt.copy_rows(q, full, g.head_dim * sizeof(float), 2 * g.head_dim * sizeof(float), g.n_head);
    rotate(q, w.qn, g.n_head, g.head_dim);
    if (score) {
        rotate(iq, w.iqn, g.idx_q_heads, g.idx_key_dim);
        qsa_index_step(st.index.pooled, iq, nullptr, qsa, step_dev, context / g.idx_block + 2, scores, stream);
    }
    topk_512_step(scores, qsa, cap, step_dev, selected, stream);
    kv_gather_step(st.keys, st.values, pages, selected, step_dev, cap, qsa, keys, values, stream);
    qsa_attend_step(q, keys, values, step_dev, cap, qsa, attn, nullptr, stream);
    qsa_gate_apply_f32(attn, full, qsa, q, stream);
    output(w.output, q);
}

// Portable miss path: use the device's actual Q8 bytes and FP32 scales. Each
// 64-code weight group spans two independently quantized activation chunks.
void Session::cpu_expert(const uint8_t* blob, float* target) {
    const int n = g.n_embd, ff = g.n_ff;
    const CannS2 shape{n, ff};
    auto dot = [&](const float* input, int width, int row, bool down) {
        const size_t start = size_t(row) * width;
        const auto* codes = blob + (down ? shape.down_codes() : 0) + start / 4;
        const auto* scale = blob + (down ? shape.down_scales() : shape.gu_scales()) + start / 32;
        float sum = 0;
        for (int i = 0; i < width; i += 64) {
            uint16_t bits;
            std::memcpy(&bits, scale + i / 32, 2);
            const float d = f32_from_f16(bits);
            for (int j = i; j < i + 64; ++j) {
                const int code = ((codes[j / 4] >> (2 * (j % 4))) & 3) - 1;
                sum += input[j] * (code * d);
            }
        }
        return sum;
    };
    for (int i = 0; i < ff; ++i) {
        const float gate = dot(host_input.data(), n, 2 * i, false);
        host_mid[i] = gate / (1.f + std::exp(-gate)) * dot(host_input.data(), n, 2 * i + 1, false);
    }
    for (int i = 0; i < ff; i += 32) {
        float maximum = 0;
        for (int j = i; j < i + 32; ++j) maximum = std::max(maximum, std::abs(host_mid[j]));
        const float d = maximum / 127.f, inv = d ? 1.f / d : 0.f;
        for (int j = i; j < i + 32; ++j) {
            const float t = host_mid[j] == 0.f ? 0.f : host_mid[j] * inv;
            host_mid[j] = std::trunc(std::clamp(t + std::copysign(.5f, t), -127.f, 127.f)) * d;
        }
    }
    for (int i = 0; i < n; ++i) target[i] = dot(host_mid.data(), ff, i, true);
}

void Session::read_expert(int layer, int rank, uint8_t* blob) {
    const int id = host_ids[rank];
    if (id < 0 || id >= g.n_expert ||
        !experts->read_at((layer * g.n_expert + id) * blob_bytes, blob, blob_bytes))
        throw std::runtime_error("CANN: invalid route or short read from experts.bin");
}

void Session::stage_cached(int layer) {
    const int begin = layer * cache_per_layer, end = begin + cache_per_layer;
    // Pin every hit before selecting any victims. Otherwise an early miss
    // could evict an older entry needed by a later rank on this same step.
    for (int i = 0; i < slots; ++i) {
        const int id = host_ids[i];
        if (id < 0 || id >= g.n_expert) throw std::runtime_error("CANN: invalid expert ID");
        const auto found = std::find(cache_ids.begin() + begin, cache_ids.begin() + end, id);
        host_slots[i] = -1;
        if (found != cache_ids.begin() + end) {
            host_slots[i] = int(found - cache_ids.begin());
            cache_age[host_slots[i]] = pos + 1;
            ++stats.cache_hits;
        }
    }
    // Pack adjacent victims into one pinned transfer. The preceding handoff
    // has already drained any use of the old weights. On a read/upload failure
    // the session stays dirty and reset invalidates the entire host directory.
    auto* blob = static_cast<uint8_t*>(staging->data());
    int first = 0, length = 0;
    auto flush = [&] {
        if (!length) return;
        upload(arena + first * blob_bytes, blob, length * blob_bytes);
        stats.uploads += length;
        stats.upload_bytes += length * blob_bytes;
        length = 0;
    };
    for (int i = 0; i < slots; ++i) {
        if (host_slots[i] >= 0) continue;
        const auto victim = std::min_element(cache_age.begin() + begin, cache_age.begin() + end);
        const int index = int(victim - cache_age.begin());
        if (index != first + length) flush();
        if (!length) first = index;
        read_expert(layer, i, blob + length * blob_bytes);
        ++length;
        cache_ids[index] = host_ids[i];
        cache_age[index] = pos + 1;
        host_slots[i] = index;
    }
    flush();
    upload(slot, host_slots.data(), slots * sizeof(int));
}

void Session::moe(const Layer& w, int layer) {
    auto stream = rt.stream();
    const int n = g.n_embd, routes = g.n_expert_used;
    prepare(w.gate, w.up);
    bf16_gemv(bf16, w.router, router, n, g.n_expert, stream);
    router_top10(router, 1, g.n_expert, routes, ids, prob, stream);
    quantize_q8_0_scaled(mixed, x_scaled, scales, n, stream);
    rt.wait();
    download(host_ids.data(), ids, routes * sizeof(int));
    if (slots < routes) {
        download(host_q8.data(), x_scaled, host_q8.size());
        download(host_scale.data(), scales, host_scale.size() * sizeof(float));
        for (int i = 0; i < n; ++i)
            host_input[i] = int8_t(host_q8[i / 32 * 34 + 2 + i % 32]) * host_scale[i / 32];
    }
    const auto& a = w.gate;
    const auto& b = w.up;
    const auto& c = w.down;
    shared_expert(x0, xk, bf16, a.form, a.codes, a.scales, a.offsets, b.form, b.codes, b.scales, b.offsets,
                  c.form, c.codes, c.scales, c.offsets, w.shared_gate, shared_scratch, shared, n, g.n_ff, 32, stream);
    auto* blob = static_cast<uint8_t*>(staging->data());
    if (cache_per_layer) {
        stage_cached(layer);
        // Device ranks are always the first `slots` rows. Write those rows
        // directly, without selecting, zero-filling or adding a second time.
        CannS2{n, int(g.n_ff)}.grouped(arena, slot, dst, nullptr, slots, blob_bytes, x_scaled, scratch, parts, stream, scales);
    } else if (slots) {
        std::fill(host_resident.begin(), host_resident.end(), -1);
        for (int i = 0; i < slots; ++i) {
            read_expert(layer, i, blob);
            upload(arena + i * blob_bytes, blob, blob_bytes);
            ++stats.uploads;
            stats.upload_bytes += blob_bytes;
            host_resident[host_ids[i]] = i;
        }
        upload(resident, host_resident.data(), host_resident.size() * sizeof(int));
        moe_hit_select(ids, resident, routes, g.n_expert, slot, dst, count, stream);
        CannS2{n, int(g.n_ff)}.grouped(arena, slot, dst, count, routes, blob_bytes, x_scaled, scratch, hits, stream, scales);
    }
    if (!cache_per_layer) std::fill(host_parts.begin(), host_parts.begin() + slots * n, 0.f);
    for (int i = slots; i < routes; ++i) {
        read_expert(layer, i, blob);
        cpu_expert(blob, host_parts.data() + i * n);
    }
    const int start = cache_per_layer ? slots * n : 0;
    if (start < routes * n)
        upload(parts + start, host_parts.data() + start, (routes * n - start) * sizeof(float));
    if (!cache_per_layer && slots) moe_hit_add(parts, hits, dst, count, routes, n, stream);
    moe_combine(parts, prob, shared, block, n, routes, stream);
}

int Session::step(int token, bool predict, float* host_logits, const std::atomic_bool* cancel) {
    if (dirty) throw std::logic_error("CANN: reset after an interrupted token");
    if (token < 0 || token >= g.n_vocab || pos >= context) throw std::out_of_range("CANN: token or position out of range");
    auto cancelled = [&] { if (cancel && cancel->load()) throw std::runtime_error("CANN: decode cancelled"); };
    cancelled();
    rt.activate();
    dirty = true;
    auto stream = rt.stream();
    int step[kStepCount];
    qsa_step_fill(step, pos, qsa);
    upload(step_dev, step, sizeof(step));
    std::fill(host_positions.begin(), host_positions.end(), pos);
    upload(positions, host_positions.data(), host_positions.size() * sizeof(int));
    const auto& e = model.embedding;
    const size_t offset = size_t(token) * g.n_embd;
    const size_t group = offset / e.form.group_elems;
    embedding_gather(e.codes + offset / (8 / e.form.code_bits), e.scales + group, e.offsets ? e.offsets + group : nullptr,
                     g.n_embd, e.form.code_bits, e.form.code_bias, e.form.group_elems, r, stream);
    for (int i = 1; i < g.hc; ++i) rt.copy_rows(r + i * g.n_embd, r, g.n_embd * 4, g.n_embd * 4, 1);
    for (int l = 0; l < g.n_layers; ++l) {
        cancelled();
        const auto& w = model.layers[l];
        mix(w.attention);
        if (is_qsa_layer(g, l)) {
            prepare(w.q, w.k, &w.v);
            qsa_layer(w, states[l]);
        } else {
            prepare(w.qkv, w.z);
            gdn_layer(w, states[l]);
        }
        gr_write(r, block, inject, gr, r, stream);
        mix(w.ffn);
        moe(w, l);
        gr_write(r, block, inject, gr, r, stream);
    }
    cancelled();
    if (predict) {
        mix(model.final);
        quantize_q8_K(mixed, xk, g.n_embd, stream);
        project(model.head, logits);
        SamplerParams params;
        params.greedy = true;
        sample_tokens(logits, 1, g.n_vocab, nullptr, 0, params, token_id, stream);
    }
    rt.wait();
    int next = -1;
    if (predict) {
        download(&next, token_id, sizeof(next));
        if (next < 0 || next >= g.n_vocab) throw std::runtime_error("CANN: invalid greedy token");
        if (host_logits) download(host_logits, logits, g.n_vocab * sizeof(float));
    }
    ++pos;
    dirty = false;
    return next;
}

struct Decoder::Impl : Session {
    Impl(const std::string& pack, Options options) : Session(pack, options, kCompiledGeometry) {}
};
Decoder::Decoder(const std::string& pack, Options options) : impl_(std::make_unique<Impl>(pack, options)) {}
Decoder::~Decoder() = default;
int Decoder::position() const { return impl_->pos; }
uint64_t Decoder::device_bytes() const { return impl_->device_bytes; }
ExpertStats Decoder::expert_stats() const { return impl_->stats; }
void Decoder::reset() { impl_->reset(); }
int Decoder::step(int token, bool predict, float* logits, const std::atomic_bool* cancel) {
    return impl_->step(token, predict, logits, cancel);
}
}  // namespace strata::core::cann
