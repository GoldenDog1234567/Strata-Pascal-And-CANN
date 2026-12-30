#pragma once

#include "strata/core/layout.hpp"
#include "strata/kernels/s_gemv.hpp"

#include <stdexcept>
#include <vector>

namespace strata::core::cann {

// Resolve every name, shape and plane once at load time. The token loop uses
// only these immutable views; no string construction or table lookup.
struct Matrix {
    kernels::SForm form;
    const uint8_t* codes = nullptr;
    const float *scales = nullptr, *offsets = nullptr;
    int width = 0, rows = 0;
};

struct Mixer {
    const float* norm;
    const uint16_t *down, *up, *inject;
};

struct Layer {
    Mixer attention{}, ffn{};
    const uint16_t *router, *shared_gate;
    Matrix gate, up, down;
    Matrix qkv, z, output, q, k, v;
    const uint16_t *alpha, *beta, *index_q, *index_k;
    const float *conv, *norm, *dt, *a, *qn, *kn, *iqn, *ikn;
};

struct Model {
    std::vector<Layer> layers;
    Mixer final{};
    Matrix embedding, head;

    void bind(const WeightTable& table, const ModelGeometry& g) {
        using namespace kernels;
        std::string error;
        if (!check_all(table, g, error)) throw std::runtime_error(error);
        auto get = [&](const std::string& name) -> const WeightRef& {
            const auto* w = table.find(name);
            if (!w || !w->data) throw std::runtime_error("CANN: missing " + name);
            return *w;
        };
        auto dense = [&](const std::string& name, bool bf16, int64_t n, int64_t rows = 0) {
            const auto& w = get(name);
            const int64_t elements = rows ? n * rows : n;
            if (w.kind != (bf16 ? WeightKind::Bf16InF32 : WeightKind::F32) || w.quantized() ||
                w.elements != elements || (rows && (w.ne0 != n || w.ne1 != rows)) ||
                w.bytes != uint64_t(elements) * (bf16 ? 2 : 4))
                throw std::runtime_error("CANN: invalid dense tensor " + name);
            return w.data;
        };
        auto bits = [&](const std::string& name, int64_t n, int64_t rows = 0) {
            return static_cast<const uint16_t*>(dense(name, true, n, rows));
        };
        auto floats = [&](const std::string& name, int64_t n) {
            return static_cast<const float*>(dense(name, false, n));
        };
        auto matrix = [&](const std::string& name, bool embed = false) {
            const auto& w = get(name);
            const int b = w.code_bits, group = w.group_elems;
            if (w.kind != WeightKind::Verbatim || w.ne0 > 8192 || w.ne1 < 1 || w.ne1 % 8 ||
                (b != 2 && b != 4 && b != 8) || w.code_bias < -255 || w.code_bias > 255 ||
                group < 16 || (group & (group - 1)) || w.ne0 % group || w.ne0 % (256 / b) ||
                (w.codebook_iq4nl && (b != 4 || embed)) || (embed && group > 2048) ||
                (w.act_kind != 0 && w.act_kind != 1) || (w.wants_q8k() && w.ne0 % 256) ||
                w.codes_bytes != uint64_t(w.elements) / (8 / b) || w.codes_bytes > UINT32_MAX ||
                w.scales_bytes != uint64_t(w.elements) / group * 4 ||
                w.offset_bytes != (w.has_offset ? w.scales_bytes : 0) ||
                w.bytes != w.codes_bytes + w.scales_bytes + w.offset_bytes)
                throw std::runtime_error("CANN: invalid quantization, dimensions or planes: " + name);
            const auto* codes = static_cast<const uint8_t*>(w.data);
            const auto* scales = reinterpret_cast<const float*>(codes + w.codes_bytes);
            SForm f{b, w.code_bias, group, w.codebook_iq4nl ? Codebook::Iq4Nl : Codebook::Affine,
                    w.has_offset, w.act_kind};
            return Matrix{f, codes, scales, w.has_offset ? scales + w.scales_bytes / 4 : nullptr,
                          int(w.ne0), int(w.ne1)};
        };
        auto mixer = [&](const std::string& prefix, bool inject) {
            return Mixer{floats(prefix + "norm.weight", g.hc_dim()),
                         bits(prefix + "down.weight", g.hc_dim(), g.hc_lr),
                         bits(prefix + "up.weight", g.hc_lr, g.hc_dim()),
                         inject ? bits(prefix + "inject.weight", g.hc_dim(), g.hc) : nullptr};
        };
        final = mixer("output_hc_", false);
        embedding = matrix("token_embd.weight", true);
        head = matrix("output.weight");
        if (embedding.width != g.n_embd || embedding.rows != g.n_vocab || head.width != g.n_embd ||
            head.rows != g.n_vocab || !head.form.act_kind)
            throw std::runtime_error("CANN: incompatible vocabulary, embedding or Q8_K output head");
        layers.resize(g.n_layers);
        for (int l = 0; l < g.n_layers; ++l) {
            const auto p = LayerView(table, l).name("");
            auto& w = layers[l];
            w.attention = mixer(p + "hc_attn_", true);
            w.ffn = mixer(p + "hc_ffn_", true);
            w.router = bits(p + "ffn_gate_inp.weight", g.n_embd, g.n_expert);
            w.shared_gate = bits(p + "ffn_gate_inp_shexp.weight", g.n_embd);
            w.gate = matrix(p + "ffn_gate_shexp.weight");
            w.up = matrix(p + "ffn_up_shexp.weight");
            w.down = matrix(p + "ffn_down_shexp.weight");
            if (is_qsa_layer(g, l)) {
                w.q = matrix(p + "attn_q.weight");
                w.k = matrix(p + "attn_k.weight");
                w.v = matrix(p + "attn_v.weight");
                w.output = matrix(p + "attn_output.weight");
                w.index_q = bits(p + "indexer.q_proj.weight", g.n_embd, g.idx_q_heads * g.idx_key_dim);
                w.index_k = bits(p + "indexer.k_proj.weight", g.n_embd, g.idx_key_dim);
                w.qn = floats(p + "attn_q_norm.weight", g.head_dim);
                w.kn = floats(p + "attn_k_norm.weight", g.head_dim);
                w.iqn = floats(p + "indexer.q_norm.weight", g.idx_key_dim);
                w.ikn = floats(p + "indexer.k_norm.weight", g.idx_key_dim);
            } else {
                w.qkv = matrix(p + "attn_qkv.weight");
                w.z = matrix(p + "attn_gate.weight");
                w.output = matrix(p + "ssm_out.weight");
                w.alpha = bits(p + "ssm_alpha.weight", g.n_embd, g.ssm_v_heads);
                w.beta = bits(p + "ssm_beta.weight", g.n_embd, g.ssm_v_heads);
                w.conv = floats(p + "ssm_conv1d.weight", g.ssm_conv_channels * g.ssm_d_conv);
                w.norm = floats(p + "ssm_norm.weight", g.ssm_state_size);
                w.dt = floats(p + "ssm_dt.bias", g.ssm_v_heads);
                w.a = floats(p + "ssm_a", g.ssm_v_heads);
            }
        }
    }
};
}  // namespace strata::core::cann
