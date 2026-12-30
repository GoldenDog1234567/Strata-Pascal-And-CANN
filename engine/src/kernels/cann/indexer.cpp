#include "device.hpp"

using namespace AscendC;
using namespace strata_cann;

// Only completed blocks consume the tail. Position zero also constructs the
// constant spare from the first raw key, using table row zero even with YaRN.
extern "C" __global__ __aicore__ void strata_index_append(
    GM_ADDR raw, GM_ADDR position, GM_ADDR weight, GM_ADDR history, GM_ADDR dead, GM_ADDR pooled,
    GM_ADDR block_pos, GM_ADDR cosines, GM_ADDR sines, uint32_t base, uint32_t dim, uint32_t block,
    uint32_t pairs, float inv_block, float inv_dim, float eps) {
    const int32_t pos = buffer<int32_t>(position, 1).GetValue(0);
    if (pos < 0 || pos >= index_cells) return;
    const uint32_t slot = pos % block, row = pos / block;
    const bool complete = slot == block - 1;
    const uint32_t first = base + row * block;
    if (complete && first > 0x7fffffff) return;
    TPipe pipe;
    TQue<TPosition::VECIN, 1> input;
    TQue<TPosition::VECOUT, 1> output;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(input, 1, ((block + 2) * dim + 2 * pairs) * sizeof(float));
    pipe.InitBuffer(output, 1, dim * sizeof(float));
    pipe.InitBuffer(scratch, (2 * dim + 8) * sizeof(float));
    auto tail = buffer(history, (block - 1) * dim);
    auto spare = buffer(dead, dim);
    auto keys = buffer(pooled, (row + 2) * dim);
    GlobalTensor<float> cos_tab, sin_tab;
    cos_tab.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cosines));
    sin_tab.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sines));
    auto src = input.AllocTensor<float>();
    DataCopy(src[slot * dim], buffer(raw, dim), dim);
    if (complete) {
        DataCopy(src, tail, (block - 1) * dim);
        DataCopy(src[(block + 1) * dim], spare, dim);
    }
    if (!pos || complete) {
        const uint64_t off = complete ? uint64_t(first) * pairs : 0;
        DataCopy(src[block * dim], buffer(weight, dim), dim);
        DataCopy(src[(block + 2) * dim], cos_tab[off], pairs);
        DataCopy(src[(block + 2) * dim + pairs], sin_tab[off], pairs);
    }
    input.EnQue(src);
    auto in = input.DeQue<float>();
    if (!complete) {
        auto out = output.AllocTensor<float>();
        DataCopy(out, in[slot * dim], dim);
        output.EnQue(out);
        auto result = output.DeQue<float>();
        DataCopy(tail[slot * dim], result, dim);
        output.FreeTensor(result);
    } else {
        for (uint32_t j = 1; j < block; ++j) Add(in, in, in[j * dim], dim);
        Muls(in, in, inv_block, dim);
        auto out = output.AllocTensor<float>();
        DataCopy(out, in[(block + 1) * dim], dim);
        output.EnQue(out);
        auto result = output.DeQue<float>();
        DataCopy(keys[(row + 1) * dim], result, dim);
        output.FreeTensor(result);
        auto record = buffer<int32_t>(block_pos, 1);
        record.SetValue(0, int32_t(first));
        DataCacheCleanAndInvalid<int32_t, CacheLine::ENTIRE_DATA_CACHE>(record);
    }
    if (!pos || complete) {
        auto norm = scratch.Get<float>();
        auto tmp = norm[dim];
        normalize(norm, in, tmp, tmp[dim], dim, inv_dim, eps);
        Mul(norm, norm, in[block * dim], dim);
        auto out = output.AllocTensor<float>();
        rotate(out, norm, in[(block + 2) * dim], in[(block + 2) * dim + pairs], tmp, dim, pairs);
        output.EnQue(out);
        auto result = output.DeQue<float>();
        DataCopy(keys[row * dim], result, dim);
        if (!pos) DataCopy(spare, result, dim);
        output.FreeTensor(result);
    }
    input.FreeTensor(in);
}

// Tile pooled rows, not cells. Fold the last short tile into its neighbour
// so a scalar GM store is used only when the entire result is under 32 bytes.
extern "C" __global__ __aicore__ void strata_index(
    GM_ADDR pooled, GM_ADDR query, GM_ADDR bias, GM_ADDR step, GM_ADDR dst, uint32_t dim, uint32_t heads,
    uint32_t block, uint32_t cells, uint32_t max_blocks, uint32_t has_bias) {
    auto state = buffer<int32_t>(step, 4);
    const uint32_t n = cells ? cells : state.GetValue(1);
    const uint32_t full = n / block, rows = full + (n % block != 0);
    if (!n || n > index_cells || rows > max_blocks || (!cells && uint32_t(state.GetValue(2)) != full)) return;
    constexpr uint32_t batch = 32, limit = batch + 8;
    const uint32_t tiles = rows <= limit ? 1 : 1 + (rows - limit + batch - 1) / batch;
    if (GetBlockIdx() >= tiles) return;
    TPipe pipe;
    TQue<TPosition::VECIN, 1> input, queries;
    TQue<TPosition::VECOUT, 1> output;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(input, 1, limit * dim * sizeof(float));
    pipe.InitBuffer(queries, 1, heads * dim * sizeof(float));
    pipe.InitBuffer(output, 1, limit * block * sizeof(float));
    pipe.InitBuffer(scratch, (dim + block + 3) * limit * sizeof(float));
    auto keys = buffer(pooled, rows * dim);
    auto extra = buffer(bias, rows);
    auto scores = buffer(dst, n);
    auto tmp = scratch.Get<float>();
    auto dot = tmp[limit * dim];
    auto sum = dot[limit];
    auto offset = sum[limit];
    auto expanded = offset[limit];
    auto src = queries.AllocTensor<float>();
    DataCopy(src, buffer(query, heads * dim), heads * dim);
    queries.EnQue(src);
    auto q = queries.DeQue<float>();
    const uint8_t stride = dim / 8;
    for (uint32_t t = GetBlockIdx(); t < tiles; t += GetBlockNum()) {
        const uint32_t start = t * batch;
        const uint32_t len = t + 1 == tiles ? rows - start : batch;
        const uint32_t count = t + 1 == tiles ? n - start * block : len * block;
        auto raw = input.AllocTensor<float>();
        DataCopy(raw, keys[start * dim], len * dim);
        input.EnQue(raw);
        auto in = input.DeQue<float>();
        Duplicate(sum, 0.f, len);
        for (uint32_t h = 0; h < heads; ++h) {
            for (uint32_t d = 0; d < dim; d += 64) {
                const uint32_t lanes = dim - d < 64 ? dim - d : 64;
                Mul(tmp[d], in[d], q[h * dim + d], lanes, len, {1, 1, 1, stride, stride, 0});
                if (d) Add(tmp, tmp, tmp[d], lanes, len, {1, 1, 1, stride, stride, stride});
            }
            WholeReduceSum(dot, tmp, dim < 64 ? dim : 64, len, 1, 1, stride);
            Maxs(dot, dot, 0.f, len);
            Add(sum, sum, dot, len);
        }
        input.FreeTensor(in);
        fence<HardEvent::V_S>();
        for (uint32_t j = 0; j < len; ++j) offset.SetValue(j, has_bias ? extra.GetValue(start + j) : 0.f);
        fence<HardEvent::S_V>();
        Add(sum, sum, offset, len);
        if (start + len > full) {
            // The finite tail bonus is applied AFTER the optional block bias.
            Duplicate(offset, 0.f, len);
            fence<HardEvent::V_S>();
            offset.SetValue(len - 1, 1e9f);
            fence<HardEvent::S_V>();
            Add(sum, sum, offset, len);
        }
        fence<HardEvent::V_S>();
        for (uint32_t j = 0; j < count; ++j) expanded.SetValue(j, sum.GetValue(j / block));
        fence<HardEvent::S_V>();
        store_row(output, scores[start * block], expanded, count);
    }
    queries.FreeTensor(q);
}

// Integer total order of IEEE scores. Signed zeros tie; NaNs sort below -inf.
__aicore__ inline uint32_t score_key(uint32_t bits) {
    const uint32_t magnitude = bits & 0x7fffffff;
    if (magnitude > 0x7f800000) return 0;
    if (!magnitude) return 0x80000000u;
    return bits >> 31 ? ~bits : bits | 0x80000000u;
}

// One core owns the output cache line. Scan contiguous tiles in vocabulary
// order so ties keep the lower token ID, including ties across tiles.
extern "C" __global__ __aicore__ void strata_greedy(GM_ADDR logits, GM_ADDR dst, uint32_t rows, uint32_t vocab) {
    TPipe pipe;
    TQue<TPosition::VECIN, 1> input;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(input, 1, tile * sizeof(float));
    pipe.InitBuffer(scratch, (tile + 8) * sizeof(float));
    auto values = buffer(logits, rows * vocab);
    auto result = buffer<int32_t>(dst, rows);
    auto work = scratch.Get<float>();
    auto peak = work[tile];
    for (uint32_t r = 0; r < rows; ++r) {
        uint32_t best = 0, index = 0;
        for (uint32_t j = 0; j < vocab;) {
            const uint32_t n = vocab - j < tile ? vocab - j : tile;
            const uint32_t aligned = n / 8 * 8;
            if (aligned) {
                auto src = input.AllocTensor<float>();
                DataCopy(src, values[r * vocab + j], aligned);
                input.EnQue(src);
                auto in = input.DeQue<float>();
                ReduceMax(peak, in, work, aligned, true);
                input.FreeTensor(in);
                fence<HardEvent::V_S>();
                const uint32_t key = score_key(peak.ReinterpretCast<uint32_t>().GetValue(0));
                if (key > best) { best = key; index = j + peak.ReinterpretCast<uint32_t>().GetValue(1); }
                fence<HardEvent::S_V>();
            }
            for (uint32_t i = aligned; i < n; ++i) {
                const uint32_t key = score_key(buffer<uint32_t>(logits, rows * vocab).GetValue(r * vocab + j + i));
                if (key > best) { best = key; index = j + i; }
            }
            j += n;
        }
        result.SetValue(r, index);
    }
    DataCacheCleanAndInvalid<int32_t, CacheLine::ENTIRE_DATA_CACHE>(result);
}

// Four radix histograms find the threshold and how many ties fit. A single
// ascending pass compacts the selected IDs in place, preserving index order.
extern "C" __global__ __aicore__ void strata_topk(GM_ADDR scores, GM_ADDR step, GM_ADDR dst,
                                                 uint32_t cells, uint32_t budget) {
    auto state = buffer<int32_t>(step, 4);
    const uint32_t n = cells ? cells : state.GetValue(1);
    const uint32_t width = n < budget ? n : budget;
    if (!n || n > index_cells || (!cells && uint32_t(state.GetValue(3)) != width)) return;
    TPipe pipe;
    TQue<TPosition::VECIN, 1> input;
    TQue<TPosition::VECOUT, 1> output;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(input, 1, ((n + 7) / 8 * 8) * sizeof(uint32_t));
    pipe.InitBuffer(output, 1, (tile + 8) * sizeof(int32_t));
    pipe.InitBuffer(scratch, 256 * sizeof(uint32_t));
    auto x = buffer<uint32_t>(scores, n);
    auto ids = buffer<int32_t>(dst, width);
    auto raw = input.AllocTensor<uint32_t>();
    const uint32_t full = n / 8 * 8;
    if (width < n && full) DataCopy(raw, x, full);
    input.EnQue(raw);
    auto keys = input.DeQue<uint32_t>();
    auto selected = keys.ReinterpretCast<int32_t>();
    if (width == n) {
        CreateVecIndex(selected, 0, n);
    } else {
        auto hist = scratch.Get<uint32_t>();
        fence<HardEvent::V_S>();
        for (uint32_t j = 0; j < n; ++j)
            keys.SetValue(j, score_key(j < full ? keys.GetValue(j) : x.GetValue(j)));
        uint32_t threshold = 0, mask = 0, ties = width;
        for (int shift = 24; shift >= 0; shift -= 8) {
            fence<HardEvent::S_V>();
            Duplicate(hist, uint32_t(0), 256);
            fence<HardEvent::V_S>();
            for (uint32_t j = 0; j < n; ++j) {
                const uint32_t key = keys.GetValue(j);
                if ((key & mask) != threshold) continue;
                const uint32_t bucket = (key >> shift) & 255;
                hist.SetValue(bucket, hist.GetValue(bucket) + 1);
            }
            for (int b = 255; b >= 0; --b) {
                const uint32_t count = hist.GetValue(b);
                if (count >= ties) {
                    threshold |= uint32_t(b) << shift;
                    break;
                }
                ties -= count;
            }
            mask |= 255u << shift;
        }
        uint32_t written = 0;
        for (uint32_t j = 0; j < n; ++j) {
            const uint32_t key = keys.GetValue(j);
            if (key < threshold || (key == threshold && !ties)) continue;
            if (key == threshold) --ties;
            selected.SetValue(written++, int32_t(j));
        }
        fence<HardEvent::S_V>();
    }
    for (uint32_t j = 0; j < width;) {
        const uint32_t count = width - j <= tile + 8 ? width - j : tile;
        store_row(output, ids[j], selected[j], count);
        j += count;
    }
    input.FreeTensor(keys);
}
