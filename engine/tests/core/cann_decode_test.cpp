// Reduced, deterministic v3 pack. Runs the same loader, two different layer
// types, CPU misses, state updates and output head as the full decoder.
#include "cann/session.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <vector>

namespace {
using namespace strata::core;
using namespace strata::core::cann;
using namespace strata::kernels;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template <class Error, class F> void rejects(F f, const char* message) {
    try { f(); } catch (const Error&) { return; }
    throw std::runtime_error(message);
}

struct Pack {
    std::ofstream data{"dense.bin", std::ios::binary};
    std::ostringstream index;
    size_t pool = 0;
    int count = 0;

    void row(const std::string& name, int kind, int n, int rows, float value, bool large = false) {
        const int size = n * std::max(rows, 1);
        const auto offset = data.tellp();
        int codes = 0, scales = 0, bytes = size * (kind == 1 ? 2 : 4);
        if (kind) {
            std::vector<float> v(size, value);
            data.write(reinterpret_cast<char*>(v.data()), size * 4);
        } else {
            // One nonzero per output row, except the embedding. The last
            // vocabulary row has twice the projection of any other row.
            codes = size / 4;
            scales = size / 64 * 4;
            bytes = codes + scales;
            std::vector<uint8_t> bits(codes, 0x55);
            if (name == "token_embd.weight") {
                std::fill(bits.begin(), bits.end(), 0xaa);
                std::fill_n(bits.begin() + n / 4, n / 4, 0xff);
            } else {
                for (int i = 0; i < rows; ++i) bits[i * n / 4] = (name == "output.weight" && i == rows - 1) ? 0x57 : 0x56;
            }
            data.write(reinterpret_cast<char*>(bits.data()), codes);
            std::vector<uint16_t> d(size / 64, f16_from_f32(value));
            data.write(reinterpret_cast<char*>(d.data()), scales / 2);
        }
        index << name << " 0 " << kind << ' ' << offset << ' ' << data.tellp() - offset << ' ' << pool << ' '
              << bytes << ' ' << n << ' ' << rows << (kind ? " 0 0 0" : " 2 -1 64") << " 0 0 " << codes << ' '
              << scales << " 0 " << !kind << ' ' << large << '\n';
        pool += (bytes + 255) / 256 * 256;
        ++count;
    }

    void mixer(const std::string& prefix, bool inject) {
        row(prefix + "norm.weight", 2, 256, 2, 1);
        row(prefix + "down.weight", 1, 512, 16, 0);
        row(prefix + "up.weight", 1, 16, 512, 0);
        if (inject) row(prefix + "inject.weight", 1, 512, 2, 0);
    }

    void write() {
        row("token_embd.weight", 0, 256, 16, 1);
        row("output.weight", 0, 256, 16, 1, true);
        mixer("output_hc_", false);
        for (int i = 0; i < 2; ++i) {
            const std::string p = "blk." + std::to_string(i) + ".";
            mixer(p + "hc_attn_", true);
            mixer(p + "hc_ffn_", true);
            row(p + "ffn_gate_inp.weight", 1, 256, 8, 0);
            row(p + "ffn_gate_inp_shexp.weight", 1, 256, 0, 0);
            row(p + "ffn_gate_shexp.weight", 0, 256, 128, 1);
            row(p + "ffn_up_shexp.weight", 0, 256, 128, 1, true);
            row(p + "ffn_down_shexp.weight", 0, 128, 256, 1);
        }
        row("blk.0.attn_qkv.weight", 0, 256, 256, 1, true);
        row("blk.0.attn_gate.weight", 0, 256, 128, 1);
        row("blk.0.ssm_out.weight", 0, 128, 256, 1);
        row("blk.0.ssm_alpha.weight", 1, 256, 8, 0);
        row("blk.0.ssm_beta.weight", 1, 256, 8, 0);
        row("blk.0.ssm_conv1d.weight", 2, 4, 256, 1);
        row("blk.0.ssm_norm.weight", 2, 16, 0, 1);
        row("blk.0.ssm_dt.bias", 2, 8, 0, 0);
        row("blk.0.ssm_a", 2, 8, 0, -1);
        row("blk.1.attn_q.weight", 0, 256, 256, 1);
        row("blk.1.attn_k.weight", 0, 256, 64, 1);
        row("blk.1.attn_v.weight", 0, 256, 64, 1);
        row("blk.1.attn_output.weight", 0, 128, 256, 1);
        row("blk.1.indexer.q_proj.weight", 1, 256, 32, .03125f);
        row("blk.1.indexer.k_proj.weight", 1, 256, 16, .03125f);
        for (const auto* role : {"q", "k"}) {
            row(std::string("blk.1.indexer.") + role + "_norm.weight", 2, 16, 0, 1);
            row(std::string("blk.1.attn_") + role + "_norm.weight", 2, 64, 0, 1);
        }
        data.close();
        std::ofstream file("index.txt");
        file << "# strata pack index v3\n# align 256 pool " << pool << " tensors " << count << '\n' << index.str();
        std::ofstream experts("experts.bin", std::ios::binary);
        const int plane = 256 * 128;
        std::vector<uint8_t> codes(3 * plane / 4, 0x55);
        for (int i = 0; i < 256; ++i) {
            codes[i * 64] = 0x56;
            codes[2 * plane / 4 + i * 32] = 0x56;
        }
        for (int i = 0; i < 16; ++i) {
            std::vector<uint16_t> scales(3 * plane / 64, f16_from_f32(i % 2 ? 1.f : .5f));
            experts.write(reinterpret_cast<char*>(codes.data()), codes.size());
            experts.write(reinterpret_cast<char*>(scales.data()), scales.size() * 2);
        }
        require(data && file && experts, "fixture write failed");
    }
};

template <class T> T get(const T* src) {
    T value;
    download(&value, src, sizeof(T));
    return value;
}

void near(float actual, float expected, const char* what, float tol = 2.e-5f) {
    if (!(std::abs(actual - expected) <= tol)) {
        std::fprintf(stderr, "%s: got %.9g, expected %.9g\n", what, actual, expected);
        throw std::runtime_error("decode parity mismatch");
    }
}

// All columns and both streams in the fixture are equal. The zero GR matrices
// halve the normalized read and leave the residual addition unscaled. Each
// nonzero projection picks one column, so Q8_0 reduces to rounding its scale.
struct Reference {
    float state = 0, prev[3]{}, residual, shared, part[2], kv, gdn, qsa;

    static float mix(float x) { return .5f * x / std::sqrt(x * x + 1.e-6f); }
    static float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }
    static float half(float x) { return f32_from_f16(f16_from_f32(x)); }
    static float q8(float x) { return 127.f * half(x / 127.f); }

    void ffn() {
        const float x = mix(residual), gate = q8(x);
        shared = .5f * q8(gate * sigmoid(gate) * x);
        for (int i = 0; i < 2; ++i) {
            const float w = i ? 1.f : .5f;
            part[i] = w * (w * x) * sigmoid(w * x) * (w * x);
        }
        residual += shared + .5f * (part[0] + part[1]);
    }

    void step(int token) {
        residual = 1.f + token;
        const float x = mix(residual), conv = prev[0] + prev[1] + prev[2] + x;
        prev[0] = prev[1]; prev[1] = prev[2]; prev[2] = x;
        const float v = conv * sigmoid(conv), k = v / std::sqrt(16 * v * v + 1.e-6f);
        // exp(-softplus(0)) and beta are both 1/2; q = k / sqrt(16).
        state = .5f * state + .5f * k * (v - 8 * k * state);
        gdn = q8(2 * mix(4 * k * state) * sigmoid(q8(x)));
        residual += gdn;
        ffn();
        const float gate = q8(mix(residual));
        // Every value rounds to the same FP16 number, regardless of attention.
        kv = half(gate);
        qsa = q8(kv * sigmoid(gate));
        residual += qsa;
        ffn();
    }
};

void check_step(Session& s, Reference& ref, int token, bool predict, int first_id = 0) {
    float logits[16]{};
    const int id = s.step(token, predict, logits, nullptr);
    require(id == (predict ? 15 : -1), "unexpected greedy prediction");
    ref.step(token);
    const float residual = get(s.r);
    std::printf("step %d: residual=%.8f expected=%.8f GDN=%.8f QSA=%.8f shared=%.8f routes=%.8f,%.8f\n",
                s.pos, residual, ref.residual, ref.gdn, ref.qsa, get(s.shared), get(s.parts), get(s.parts + 256));
    if (predict) for (int i = 0; i < 16; ++i)
        near(logits[i], (i == 15 ? 2 : 1) * Reference::mix(ref.residual), "output projection");
    require(get(s.ids) == first_id && get(s.ids + 1) == first_id + 1, "route tie order");
    int step[kStepCount], selected[5];
    download(step, s.step_dev, sizeof(step));
    const int width = std::min(s.pos, s.cap);
    require(step[kStepPos] == s.pos - 1 && step[kStepNKv] == s.pos && step[kStepNBid] == s.pos / 4 &&
            step[kStepWidth] == width && width <= 5, "incorrect step counts");
    download(selected, s.selected, width * sizeof(int));
    // At 5 cells with a width of 4 the raw tail wins, followed by the first
    // three tied cells from the completed block. IDs are returned in order.
    for (int i = 0; i < width; ++i)
        require(selected[i] == (i == width - 1 ? s.pos - 1 : i), "wrong selected cell");
    const auto& index = s.states[1].index;
    near(get(index.pooled + (s.pos / 4) * 16), 1.f, "moving indexer spare");
    if (s.pos % 4) near(get(index.tail + ((s.pos - 1) % 4) * 16), 4.f, "raw indexer tail");
    if (s.pos >= 4) near(get(index.pooled), 1.f, "completed index block");
    for (int i = 0; i < 2; ++i) {
        near(get(s.parts + i * 256), ref.part[i], "expert output");
        near(get(s.prob + i), .5f, "route weight");
    }
    near(get(s.shared), ref.shared, "shared expert");
    near(f32_from_f16(get(s.states[1].values + 64 * (s.pos - 1))), ref.kv, "KV position");
    float values[2048];
    download(values, s.states[0].history, 768 * sizeof(float));
    for (int i = 0; i < 768; ++i) near(values[i], ref.prev[i % 3], "GDN convolution");
    download(values, s.states[0].recurrent, sizeof(values));
    for (float value : values) near(value, ref.state, "GDN recurrence");
    download(values, s.r, 512 * sizeof(float));
    for (int i = 0; i < 512; ++i) near(values[i], ref.residual, "residual chain");
}

void check_cache(ModelGeometry g) {
    g.idx_top_k = 1;  // exercise the switch from identity to scored selection at step 5
    Session s(".", {0, 5, 2, 3}, g);
    rejects<std::invalid_argument>([&] { Session bad(".", {0, 4, 2, 1}, g); }, "undersized cache accepted");
    rejects<std::invalid_argument>([&] { Session bad(".", {0, 4, 0, 1}, g); }, "cache without slots accepted");
    Reference ref;
    auto traffic = [&](size_t uploads, size_t hits) {
        require(s.stats.uploads == uploads && s.stats.cache_hits == hits &&
                s.stats.upload_bytes == uploads * s.blob_bytes, "wrong expert cache traffic");
    };
    check_step(s, ref, 0, true);
    traffic(4, 0);
    check_step(s, ref, 1, true);
    traffic(4, 4);
    // Even/odd expert pairs have identical weights. Change the second layer's
    // winners to force a cold fill followed by eviction of the oldest slot.
    std::vector<uint16_t> router(8 * 256);
    auto* weights = const_cast<uint16_t*>(s.model.layers[1].router);
    std::fill_n(router.begin() + 2 * 256, 2 * 256, bf16_from_f32(.25f));
    upload(weights, router.data(), router.size() * 2);
    check_step(s, ref, 0, true, 2);
    traffic(6, 6);
    // Rank zero now misses while rank one is the oldest resident. A one-pass
    // eviction algorithm would accidentally discard that second hit.
    std::fill(router.begin(), router.end(), 0);
    upload(weights, router.data(), router.size() * 2);
    check_step(s, ref, 1, true);
    traffic(7, 9);
    check_step(s, ref, 0, true);
    traffic(7, 13);
    s.reset();
    traffic(0, 0);
    require(std::all_of(s.cache_ids.begin(), s.cache_ids.end(), [](int id) { return id < 0; }), "cache survived reset");
    Session mixed(".", {0, 1, 1, 1}, g);
    Reference other;
    check_step(mixed, other, 0, true);
    require(mixed.stats.uploads == 2 && !mixed.stats.cache_hits, "cache mixed route count");
    std::puts("CANN cache: cold fill, reuse, layer isolation, eviction, mixed routes and reset passed");
}
}  // namespace

int main(int argc, char** argv) try {
    if (argc == 2 && std::string(argv[1]) == "runtime") {
        // Alternate two independent sessions and repeat each host handoff.
        Runtime first(0);
        first.check_budget(1024);
        rejects<std::invalid_argument>([] { Runtime invalid(-1); }, "negative device accepted");
        rejects<std::exception>([&] { first.check_budget(SIZE_MAX); }, "impossible budget accepted");
        rejects<std::invalid_argument>([] { Allocation invalid(0); }, "empty allocation accepted");
        Allocation src(512), dst(256), pinned(512, true);
        rejects<std::invalid_argument>([&] { dst.zero(257); }, "oversize clear accepted");
        rejects<std::invalid_argument>([&] { first.copy_rows(dst.data(), src.data(), 128, 64, 2); },
                                       "invalid pitch accepted");
        auto* input = static_cast<int*>(pinned.data());
        for (int i = 0; i < 128; ++i) input[i] = 1 + i;
        upload(src.data(), input, 512);
        for (int pass = 0; pass < 2; ++pass) {
            {
                Runtime second(0);
                Allocation other(128);
                other.zero(128);
                second.wait();
                require(get(static_cast<int*>(other.data())) == 0, "second context clear");
            }
            first.activate();
            dst.zero(256);
            first.copy_rows(dst.data(), static_cast<int*>(src.data()) + 16 * pass, 64, 128, 4);
            first.wait();
            int result[64];
            download(result, dst.data(), 256);
            for (int i = 0; i < 64; ++i)
                require(result[i] == input[(i / 16) * 32 + i % 16 + pass * 16], "strided copy");
        }
        std::puts("CANN runtime: two sessions, repeated handoff, pinned upload and Q/gate split passed");
        return 0;
    }
    char pattern[] = "decode-XXXXXX";
    require(mkdtemp(pattern) != nullptr, "cannot create fixture directory");
    std::filesystem::current_path(pattern);
    Pack{}.write();
    ModelGeometry g;
    g.n_layers = g.qsa_interval = 2;
    g.hc = g.n_head = g.idx_q_heads = g.n_expert_used = 2;
    g.n_head_kv = 1;
    g.head_dim = 64;
    g.idx_key_dim = g.ssm_state_size = g.n_rot = g.hc_lr = g.n_vocab = 16;
    g.n_embd = g.ssm_conv_channels = 256;
    g.ssm_k_heads = g.idx_top_k = 4;
    g.n_expert = g.ssm_v_heads = 8;
    g.ssm_value_dim = g.n_ff = g.n_ff_shexp = 128;
    if (argc == 2 && std::string(argv[1]) == "cache") {
        check_cache(g);
        return 0;
    }
    Session session(".", {0, 5, 1}, g);
    // Reject corrupt and truncated metadata before using the destination.
    std::filesystem::create_directory("bad");
    std::ofstream("bad/index.txt") << "# align 64 pool 64 tensors 1\n"
        "wrong.weight 0 2 0 128 0 64 16 0 0 0 0 0 0 0 0 0 0 0\n";
    rejects<std::runtime_error>([&] { Session bad("bad", {0, 1, 0}, g); }, "missing experts accepted");
    session.rt.activate();
    WeightTable table;
    std::string error;
    require(!table.load("bad", session.memory->data(), 64, error) && error.find("wrong.weight") != std::string::npos,
            "bad copy size not rejected at index validation");
    // Both plain F16 storage formats emitted by pack_index.py are legal for
    // auxiliary rows. Check the bytes after a direct copy and a conversion.
    std::filesystem::create_directory("aux");
    std::ofstream("aux/index.txt") << "# strata pack index v3\n# align 64 pool 128 tensors 2\n"
        "half.weight 0 0 0 32 0 32 16 0 0 0 0 0 0 0 0 0 0 0\n"
        "promoted.weight 0 3 32 64 64 32 16 0 0 0 0 0 0 0 0 0 0 0\n";
    const std::vector<uint16_t> raw(16, f16_from_f32(-.25f));
    const std::vector<float> promoted(16, 1.5f);
    std::ofstream("aux/dense.bin", std::ios::binary)
        .write(reinterpret_cast<const char*>(raw.data()), 32)
        .write(reinterpret_cast<const char*>(promoted.data()), 64);
    Allocation aux(128);
    require(table.load("aux", aux.data(), 128, error), "legal auxiliary F16 rows rejected");
    require(get(static_cast<uint16_t*>(aux.data()) + 15) == raw.back() &&
            get(static_cast<uint16_t*>(aux.data()) + 47) == f16_from_f32(promoted.back()), "F16 upload mismatch");
    rejects<std::out_of_range>([&] { session.step(16, true, nullptr, nullptr); }, "bad input ID accepted");
    std::atomic_bool stop{true};
    rejects<std::runtime_error>([&] { session.step(0, true, nullptr, &stop); }, "cancel ignored");
    require(!session.pos && !session.dirty, "cancel changed clean state");
    // Interrupt after the first recurrent update, with work already queued.
    auto& norm = session.model.layers[0].ffn.norm;
    const auto* saved = norm;
    norm = nullptr;
    rejects<std::invalid_argument>([&] { session.step(1, false, nullptr, nullptr); }, "bad layer accepted");
    norm = saved;
    rejects<std::logic_error>([&] { session.step(0, true, nullptr, nullptr); }, "partial step reused");
    session.reset();
    Reference ref;
    check_step(session, ref, 0, false);
    const float first = get(session.states[0].recurrent);
    const float mixed = get(session.r);
    require(get(session.count) == 1 && get(session.dst) == 0, "unexpected hit count or destination");
    {
        Session cpu_only(".", {0, 2, 0}, g);
        Reference other;
        check_step(cpu_only, other, 0, true);
        near(get(cpu_only.r), mixed, "mixed and CPU routes disagree");
        check_step(session, ref, 1, true);
        cpu_only.rt.activate();
        near(get(cpu_only.r), mixed, "interleaved session changed");
    }
    session.rt.activate();
    require(get(session.states[0].recurrent) > first && get(session.states[0].history + 1) > .49f,
            "GDN history was not carried forward");
    check_step(session, ref, 0, false);
    check_step(session, ref, 1, true);
    check_step(session, ref, 0, true);
    rejects<std::out_of_range>([&] { session.step(0, true, nullptr, nullptr); }, "context overflow accepted");
    session.reset();
    require(!session.pos && !get(session.states[0].recurrent) && !get(session.states[1].values), "reset failed");
    require(!get(session.states[1].index.pooled + 16) && !get(session.states[1].values + 256), "page reset failed");
    std::puts("CANN decode: v3 pack, five steps across a page, mixed experts, logits and recovery passed");
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "cann_decode_test: %s\n", error.what());
    return 1;
}
