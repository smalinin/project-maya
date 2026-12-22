#include "model.hpp"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml.h"
#include <charconv>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
using namespace std;
namespace glimmer {
using Tensor = ggml_tensor *;
constexpr uint64_t MiB = 1ull << 20;
static void check(bool valid, const string &reason) {
    if (!valid)
        throw runtime_error(reason);
}
Tokens parse_numbers(const string &s) {
    Tokens r;
    istringstream stream(s);
    string x;
    while (getline(stream, x, ',')) {
        int v = 0;
        auto [p, ec] = from_chars(x.data(), x.data() + x.size(), v);
        check(ec == errc() && p == x.data() + x.size() && v >= 0, "bad integer: " + x);
        r.push_back(v);
    }
    check(!r.empty() && s.back() != ',', "expected comma-separated integers");
    return r;
}
static string prefix(int i) { return "blk." + to_string(i) + "."; }
using Context = unique_ptr<ggml_context, decltype(&ggml_free)>;
using Buffer = unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;
static Context context(size_t bytes) {
    Context c(ggml_init({bytes, nullptr, true}), ggml_free);
    check(bool(c), "ggml_init failed");
    return c;
}
// GGML's graph traversal updates tensor flags. Share only device storage,
// never a mutable tensor descriptor between concurrent graphs.
static void borrow_weights(ggml_context *ctx, map<string, Tensor> &dest, const map<string, Tensor> &source) {
    for (auto &[name, tensor] : source) {
        auto copy = ggml_dup_tensor(ctx, tensor);
        ggml_set_name(copy, name.c_str());
        check(ggml_backend_tensor_alloc(tensor->buffer, copy, tensor->data) == GGML_STATUS_SUCCESS,
              "cannot bind shared weight " + name);
        dest.emplace(name, copy);
    }
}
#include "companions.hpp"
Model::Model(Options o) : opt(move(o)), file(opt.path) {
    const auto &md = file.metadata();
    auto num = [&](string key) { return md.at("muse-glimmer." + key).num(); };
    check(md.at("general.architecture").s == "muse-glimmer", "expected a Muse Glimmer text GGUF");
    check(num("block_count") == N && num("embedding_length") == E && num("feed_forward_length") == FF &&
              num("attention.head_count") == H && num("attention.head_count_kv") == KV &&
              num("attention.key_length") == D && num("attention.value_length") == D &&
              num("attention.sliding_window") == W && md.at("tokenizer.ggml.tokens").count == V,
          "unsupported Glimmer model dimensions");
    check(opt.ctx > 0 && opt.ctx <= 1048576 && opt.ctx <= num("context_length") && opt.chunk > 0 &&
              opt.chunk <= 2048 && opt.reserve >= 0,
          "invalid context, chunk (1..2048) or VRAM reserve");
    check(opt.parallel >= 1 && opt.parallel <= 8, "expected --parallel 1..8");
    check(opt.batch_decode >= 1 && opt.batch_decode <= opt.parallel, "--batch-decode must be in 1..parallel");
    if (!opt.draft.empty()) {
        check(opt.nmax >= 1 && opt.nmax <= 15 && opt.pmin >= 0 && opt.pmin <= 1 && opt.chunk > opt.nmax,
              "DFlash expects n-max 1..15 below chunk, p-min 0..1");
        draft = make_shared<Companion>(opt.draft, true);
        draft_bytes = draft->bytes + uint64_t(5 * 1024 * 4) * opt.ring() * opt.parallel;
    }
    if (!opt.vision.empty()) {
        vision = make_shared<Companion>(opt.vision, false);
        vision_bytes = vision->bytes;
    }
    base = num("rope.freq_base");
    eps = num("attention.layer_norm_rms_epsilon");
    cap = num("final_logit_softcapping");
    scale = num("logit_scale");
    check(eps > 0 && base > 0 && cap > 0 && scale > 0, "invalid model scales");
    auto &pattern = md.at("muse-glimmer.attention.sliding_window_pattern").items;
    check(pattern.size() == N, "missing SWA pattern");
    vector<pair<uint64_t, uint64_t>> ranges;
    auto weight = [&](string key, int x, int y = 0) {
        string name = key + ".weight";
        auto t = file.find(name);
        check(t && t->shape.size() >= (y ? 2 : 1) && t->shape[0] == uint64_t(x) &&
                  (!y || t->shape[1] == uint64_t(y)) &&
                  all_of(t->shape.begin() + (y ? 2 : 1), t->shape.end(), [](auto d) { return d == 1; }),
              "missing or wrong shape: " + name);
        check(y ? (t->type == GGML_TYPE_BF16 || t->type == GGML_TYPE_Q8_0 || t->type == GGML_TYPE_Q4_K)
                : t->type == GGML_TYPE_F32,
              "unsupported type: " + name);
        uint64_t len = ggml_row_size(ggml_type(t->type), x) * max(1, y);
        uint64_t size = file.file_size() - file.data_start();
        check(t->offset <= size && len <= size - t->offset, "truncated tensor: " + name);
        ranges.emplace_back(t->offset, t->offset + len);
        return len;
    };
    emb = weight("token_embd", E, V);
    out = weight("output", E, V) + weight("output_norm", E);
    for (int i = 0; i < N; ++i) {
        local[i] = pattern[i].u;
        auto p = prefix(i);
        for (auto key : {"attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"})
            bytes[i] += weight(p + key, E);
        for (auto key : {"attn_q_norm", "attn_k_norm"})
            bytes[i] += weight(p + key, D);
        for (auto key : {"attn_q", "attn_gate"})
            bytes[i] += weight(p + key, E, D * H);
        for (auto key : {"attn_k", "attn_v"})
            bytes[i] += weight(p + key, E, D * KV);
        bytes[i] += weight(p + "attn_output", D * H, E);
        for (auto key : {"ffn_up", "ffn_gate"})
            bytes[i] += weight(p + key, E, FF);
        bytes[i] += weight(p + "ffn_down", FF, E);
    }
    check(ranges.size() == file.tensors().size(), "unexpected Glimmer tensors");
    sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i)
        check(ranges[i - 1].second <= ranges[i].first, "overlapping tensors");
}
static int padded(int n) { return (n + 255) / 256 * 256; }
int Model::slots(bool sw) const {
    // All rows of a batch are stored before its first query is evaluated.
    // Keep an extra batch for that write, including speculative verification.
    return padded(sw && !opt.full ? min(opt.ctx, opt.ring()) : opt.ctx);
}
vector<Part> Model::plan() const {
    int n = opt.devices.size();
    check(n >= 1 && n <= N && set<int>(opt.devices.begin(), opt.devices.end()).size() == size_t(n),
          "invalid GPU list");
    vector<uint64_t> available(n);
    for (int i = 0; i < n; ++i) {
        int id = opt.devices[i];
        check(id >= 0 && id < ggml_backend_cuda_get_device_count(), "GPU not visible: " + to_string(id));
        size_t free, total;
        ggml_backend_cuda_get_device_memory(id, &free, &total);
        available[i] = free;
    }
    Tokens counts;
    if (opt.split != "auto") {
        counts = parse_numbers(opt.split);
        check(int(counts.size()) == n && accumulate(counts.begin(), counts.end(), 0LL) == N,
              "expected layer counts summing to 52");
    }

    // Stage::build allocates one F16 mask per attention kind present, and
    // Stage owns a full-width scratch pair only for compact SWA. A GPU with
    // just the final global layer needs neither a second mask nor SWA scratch.
    const uint64_t width = slots(false);
    const int verify = opt.batch_decode * (draft ? opt.nmax + 1 : 1);
    const uint64_t rows = max(min(opt.chunk, opt.ctx), verify);
    const uint64_t mask = width * rows * sizeof(uint16_t);
    const uint64_t reserve = uint64_t(opt.reserve) * MiB;
    vector<vector<Part>> ranges(N, vector<Part>(N + 1));
    for (int i = 0; i < N; ++i) {
        bool sw = false, global = false;
        uint64_t weights = i == 0 ? emb : 0, cache = 0;
        for (int j = i; j < N; ++j) {
            sw |= local[j];
            global |= !local[j];
            weights += bytes[j];
            cache += uint64_t(slots(local[j])) * D * KV * 4;
            if (j == N - 1)
                weights += out;
            uint64_t scratch = sw && slots(true) < slots(false) ? width * D * KV * 4 : 0;
            // Each slot owns its graph allocator, including prefill. Keep
            // headroom for CUDA temporaries even when only one slot decodes.
            uint64_t workspace = 512 * MiB + rows * 512 * 1024 + (sw + global) * mask;
            if (i == 0 && vision)
                workspace += 1536 * MiB;
            if (j == N - 1 && draft)
                workspace += 512 * MiB;
            ranges[i][j + 1] = {-1, i, j + 1, weights, cache * opt.parallel,
                                scratch * opt.parallel, workspace * opt.parallel};
        }
    }
    auto required = [&](const Part &p) {
        return p.weights + p.cache + p.scratch + p.workspace + reserve +
               (p.first == 0 ? vision_bytes : 0) + (p.end == N ? draft_bytes : 0);
    };
    // Balance layer bytes against the room left after each stage's fixed
    // costs. A small end card must not force a lopsided split on the others.
    vector<Part> parts;
    using Score = pair<double, double>; // maximum load, then sum of squared loads
    const Score invalid{2, 0};
    Score best = invalid;
    auto try_order = [&](const Tokens &order) {
        vector<vector<int>> parent(n + 1, vector<int>(N + 1, -1));
        vector<Score> dp(N + 1, invalid);
        dp[0] = {0, 0};
        for (int d = 0; d < n; ++d) {
            vector<Score> next(N + 1, invalid);
            uint64_t room = available[order[d]];
            for (int i = d; i < N; ++i) {
                if (dp[i] == invalid)
                    continue;
                for (int j = i + 1; j <= N - (n - d - 1); ++j) {
                    const auto &p = ranges[i][j];
                    auto used = required(p);
                    if (used > room)
                        break;
                    if (!counts.empty() && counts[d] != j - i)
                        continue;
                    auto layers = p.weights + p.cache - (i == 0 ? emb : 0) - (j == N ? out : 0);
                    double load = double(layers) / (room - used + layers);
                    Score score{max(dp[i].first, load), dp[i].second + load * load};
                    if (score < next[j]) {
                        next[j] = score;
                        parent[d + 1][j] = i;
                    }
                }
            }
            dp.swap(next);
        }
        if (dp[N] >= best)
            return;
        best = dp[N];
        parts.resize(n);
        for (int d = n - 1, j = N; d >= 0; --d) {
            int i = parent[d + 1][j];
            parts[d] = ranges[i][j];
            parts[d].gpu = opt.devices[order[d]];
            j = i;
        }
    };
    Tokens order(n);
    iota(order.begin(), order.end(), 0);
    try_order(order);
    if (parts.empty() && counts.empty()) {
        // Vision and DFlash are tied to the first and last stages. Retry
        // alternative endpoints within the user's selected devices only.
        for (int a = 0; a < n; ++a) {
            swap(order.front(), order[a]);
            for (int b = 1; b < n; ++b) {
                swap(order.back(), order[b]);
                try_order(order);
                swap(order.back(), order[b]);
            }
            swap(order.front(), order[a]);
        }
    }
    check(!parts.empty(), "no contiguous split fits weights + KV + workspace. Reduce context, parallel or chunk");
    for (auto &p : parts) {
        auto slot = find(opt.devices.begin(), opt.devices.end(), p.gpu) - opt.devices.begin();
        cerr << "GPU " << p.gpu << " layers=" << p.first << "-" << p.end - 1
             << " free_MiB=" << available[slot] / MiB << " kv_MiB=" << p.cache / MiB
             << " swa_scratch_MiB=" << p.scratch / MiB << " workspace_MiB=" << p.workspace / MiB
             << " planned_MiB=" << required(p) / MiB << " reserve_MiB=" << opt.reserve << "\n";
    }
    return parts;
}

// Shared projections, private KV. A column range never spans two requests.
static Tensor columns(ggml_context *c, Tensor x, int dim, int offset, int len) {
    auto flat = ggml_reshape_2d(c, x, dim, ggml_nelements(x) / dim);
    if (flat->ne[1] == len)
        return flat;
    return ggml_view_2d(c, flat, dim, len, flat->nb[1], offset * flat->nb[1]);
}
static Tensor attention(ggml_context *c, Tensor q, Tensor k, Tensor v, Tensor mask, int heads, int offset) {
    const int width = mask->ne[0], len = mask->ne[1];
    if (len != q->ne[2])
        q = ggml_view_3d(c, q, D, H, len, q->nb[1], q->nb[2], offset * q->nb[2]);
    auto view = [&](Tensor t) {
        auto x = ggml_view_3d(c, t, D, heads, width, D * sizeof(uint16_t), D * heads * sizeof(uint16_t), 0);
        return ggml_permute(c, x, 0, 2, 1, 3);
    };
    auto a =
        ggml_flash_attn_ext(c, ggml_permute(c, q, 0, 2, 1, 3), view(k), view(v), mask, 1.f / sqrtf(D), 0, 0);
    ggml_prec_set_acc(a, GGML_PREC_F32);
    return ggml_reshape_2d(c, a, D * H, len);
}
struct Stage {
    const Model &m;
    Part part;
    unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend;
    Context tensors = context(2 * MiB);
    Buffer weights{nullptr, ggml_backend_buffer_free}, cache{nullptr, ggml_backend_buffer_free};
    map<string, Tensor> w;
    Tensor keys[N]{}, values[N]{}, scratch[2]{};
    unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> alloc{nullptr, ggml_gallocr_free};
    Context graph_ctx{nullptr, ggml_free};
    ggml_cgraph *graph = nullptr;
    Tensor input = nullptr, pos = nullptr, result = nullptr;
    struct Lane {
        Stage *state;
        int start, len;
        Tensor rows[2]{}, mask[2]{}, scatter = nullptr;
        int width() const { return padded(start + len); }
        bool matches(const Lane &other) const {
            return state == other.state && len == other.len && width() == other.width();
        }
    };
    vector<Lane> lanes;
    int batch = 0;
    bool want_logits = false, verify_all = false, embed_input = false;
    Tensor tap[5]{};
    Stage(const Model &model, Part p, const Stage *owner)
        : m(model), part(p), backend(ggml_backend_cuda_init(p.gpu), ggml_backend_free) {
        check(bool(backend), "CUDA backend unavailable");
        alloc.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend.get())));
        if (owner) {
            borrow_weights(tensors.get(), w, owner->w);
        } else {
            for (auto &t : m.file.tensors()) {
                if (t.name.starts_with("blk.")) {
                    int i = stoi(t.name.substr(4));
                    if (i < p.first || i >= p.end)
                        continue;
                } else if (t.name == "token_embd.weight" ? p.first != 0 : p.end != N)
                    continue;
                auto a = ggml_new_tensor_2d(tensors.get(), ggml_type(t.type), t.shape[0],
                                            t.shape.size() == 1 ? 1 : t.shape[1]);
                ggml_set_name(a, t.name.c_str());
                w.emplace(t.name, a);
            }
            weights.reset(ggml_backend_alloc_ctx_tensors(tensors.get(), backend.get()));
            check(bool(weights), "weights allocation failed");
            ggml_backend_buffer_set_usage(weights.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            for (auto &t : m.file.tensors())
                if (auto it = w.find(t.name); it != w.end()) {
                    ggml_backend_tensor_set(it->second, m.file.tensor_data(t), 0, ggml_nbytes(it->second));
                }
        }
        for (int i = p.first; i < p.end; ++i) {
            keys[i] = ggml_new_tensor_2d(tensors.get(), GGML_TYPE_F16, D * KV, m.slots(m.local[i]));
            values[i] = ggml_dup_tensor(tensors.get(), keys[i]);
        }
        // Recreate absolute row offsets in one shared pair of buffers. This keeps
        // Flash Attention's tile/reduction order identical to the full KV path.
        if (m.slots(true) < m.slots(false) &&
            any_of(m.local + p.first, m.local + p.end, [](bool b) { return b; }))
            for (auto &t : scratch)
                t = ggml_new_tensor_2d(tensors.get(), GGML_TYPE_F16, D * KV, m.slots(false));
        cache.reset(ggml_backend_alloc_ctx_tensors(tensors.get(), backend.get()));
        check(bool(cache), "KV allocation failed");
        ggml_backend_buffer_clear(cache.get(), 0);
    }

    void build(int n, span<const Lane> layout, bool output, bool verify, bool visual) {
        if (batch == n && output == want_logits && verify == verify_all && visual == embed_input &&
            equal(lanes.begin(), lanes.end(), layout.begin(), layout.end(),
                  [](auto &a, auto &b) { return a.matches(b); })) {
            for (size_t i = 0; i < lanes.size(); ++i)
                lanes[i].start = layout[i].start;
            return;
        }
        lanes.assign(layout.begin(), layout.end());
        batch = 0;
        verify_all = verify;
        embed_input = visual;
        graph_ctx = context((lanes.size() > 1 ? 24 : 12) * MiB);
        auto c = graph_ctx.get();
        graph = ggml_new_graph_custom(c, lanes.size() > 1 ? 16384 : 8192, false);
        auto in = [&](ggml_type type, int a, int b = 1) {
            auto t = ggml_new_tensor_2d(c, type, a, b);
            ggml_set_input(t);
            return t;
        };
        pos = in(GGML_TYPE_I32, n);
        for (auto &lane : lanes) {
            if (lane.state->scratch[0] && lane.width() > m.slots(true))
                lane.scatter = in(GGML_TYPE_I64, m.slots(true));
            for (int i = part.first; i < part.end; ++i) {
                int k = m.local[i];
                if (!lane.rows[k]) {
                    lane.rows[k] = in(GGML_TYPE_I64, lane.len);
                    lane.mask[k] = in(GGML_TYPE_F16, lane.width(), lane.len);
                }
            }
        }
        auto norm = [&](Tensor x, const string &name, float eps) {
            return ggml_mul(c, ggml_rms_norm(c, x, eps), w.at(name + ".weight"));
        };
        Tensor x;
        if (part.first == 0) {
            input = visual ? in(GGML_TYPE_F32, E, n) : in(GGML_TYPE_I32, n);
            x = ggml_rms_norm(c, visual ? input : ggml_get_rows(c, w.at("token_embd.weight"), input), m.eps);
        } else
            x = input = in(GGML_TYPE_F32, E, n);
        for (int i = part.first; i < part.end; ++i) {
            if (m.draft && i % 12 == 2) {
                tap[i / 12] = x;
                ggml_set_output(x);
            }
            int sw = m.local[i];
            auto p = prefix(i);
            auto mm = [&](const char *name, Tensor a) {
                return ggml_mul_mat(c, w.at(p + name + ".weight"), a);
            };
            Tensor a = norm(x, p + "attn_norm", m.eps);
            auto qk = [&](string key, int heads) {
                auto h = ggml_reshape_3d(c, mm(key.c_str(), a), D, heads, n);
                h = norm(h, p + key + "_norm", m.eps);
                if (sw)
                    h = ggml_rope_ext(c, h, pos, nullptr, D, GGML_ROPE_TYPE_NORMAL, 1048576, m.base, 1, 0, 1,
                                      0, 0);
                return h;
            };
            auto q = qk("attn_q", H);
            auto k = qk("attn_k", KV);
            auto v = mm("attn_v", a);
            Tensor attended = nullptr;
            int offset = 0;
            for (auto &lane : lanes) {
                auto store = [&](Tensor dest, Tensor src, int which) {
                    auto block = columns(c, src, D * KV, offset, lane.len);
                    auto updated = ggml_set_rows(c, dest, block, lane.rows[sw]);
                    ggml_build_forward_expand(graph, updated);
                    if (sw && lane.scatter) {
                        updated = ggml_set_rows(c, lane.state->scratch[which], updated, lane.scatter);
                        ggml_build_forward_expand(graph, updated);
                    }
                    return updated;
                };
                auto ck = store(lane.state->keys[i], k, 0);
                auto cv = store(lane.state->values[i], v, 1);
                auto part_out = attention(c, q, ck, cv, lane.mask[sw], KV, offset);
                if (sw && lane.scatter)
                    ggml_build_forward_expand(graph, part_out);
                attended = attended ? ggml_concat(c, attended, part_out, 1) : part_out;
                offset += lane.len;
            }
            // At the last layer only the final token needs a gate, output projection and MLP.
            if (i == N - 1 && n > 1 && !verify) {
                auto last = [&](Tensor t) {
                    return ggml_view_2d(c, t, t->ne[0], 1, t->nb[1], t->nb[1] * (n - 1));
                };
                attended = last(attended);
                x = last(x);
                a = last(a);
            }
            auto gated = ggml_mul(c, attended, ggml_sigmoid(c, mm("attn_gate", a)));
            x = ggml_add(c, norm(mm("attn_output", gated), p + "post_attention_norm", 1e-8f), x);
            auto f = norm(x, p + "ffn_norm", m.eps);
            auto up = mm("ffn_up", f);
            auto gate = mm("ffn_gate", f);
            auto ff = mm("ffn_down", ggml_swiglu_split(c, gate, up));
            x = ggml_add(c, norm(ff, p + "post_ffw_norm", 1e-8f), x);
        }
        if (part.end == N && output) {
            auto z = ggml_mul_mat(c, w.at("output.weight"), norm(x, "output_norm", m.eps));
            z = ggml_scale(c, z, m.scale);
            x = ggml_scale(c, ggml_tanh(c, ggml_scale(c, z, 1.f / m.cap)), m.cap);
        }
        result = x;
        ggml_set_output(result);
        ggml_build_forward_expand(graph, result);
        check(ggml_gallocr_alloc_graph(alloc.get(), graph), "graph allocation failed");
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            auto node = ggml_graph_node(graph, i);
            check(ggml_backend_supports_op(backend.get(), node),
                  string("CUDA unsupported: ") + ggml_op_desc(node));
        }
        want_logits = output;
        batch = n;
    }
    void compute(span<const int32_t> ids, span<const Lane> layout, Tensor previous, bool output, bool verify,
                 span<const float> media) {
        int n = ids.size();
        build(n, layout, output, verify, !previous && !media.empty());
        if (previous)
            ggml_backend_tensor_copy(previous, input);
        else if (!media.empty())
            ggml_backend_tensor_set(input, media.data(), 0, media.size_bytes());
        else
            ggml_backend_tensor_set(input, ids.data(), 0, ids.size_bytes());
        Tokens positions(n);
        int off = 0;
        for (auto &lane : lanes) {
            iota(positions.begin() + off, positions.begin() + off + lane.len, lane.start);
            off += lane.len;
            set_mask(lane);
        }
        if (lanes.front().rows[1])
            ggml_backend_tensor_set(pos, positions.data(), 0, n * sizeof(int));
        check(ggml_backend_graph_compute(backend.get(), graph) == GGML_STATUS_SUCCESS, "CUDA graph failed");
    }
    void set_mask(const Lane &lane) {
        const auto &[state, start, n, rows, mask, scatter] = lane;
        const int end = start + n;
        if (scatter) {
            int cap = m.slots(true);
            vector<int64_t> at(cap);
            for (int i = end - cap; i < end; ++i)
                at[i % cap] = i;
            ggml_backend_tensor_set(scatter, at.data(), 0, cap * sizeof(int64_t));
        }
        for (int k = 0; k < 2; ++k)
            if (rows[k]) {
                const int size = lane.width();
                vector<int64_t> index(n);
                vector<uint16_t> bias(size_t(n) * size, 0xfc00); // -infinity in fp16
                for (int j = 0; j < n; ++j) {
                    const int t = start + j;
                    index[j] = t % m.slots(k);
                    int first = k ? max(t - W + 1, 0) : 0;
                    auto row = bias.begin() + size_t(j) * size;
                    fill(row + first, row + t + 1, 0);
                }
                ggml_backend_tensor_set(rows[k], index.data(), 0, n * sizeof(int64_t));
                ggml_backend_tensor_set(mask[k], bias.data(), 0, bias.size() * sizeof(uint16_t));
            }
    }
};

#include "draft.hpp"
#include "vision.hpp"

Engine::Engine(const Model &m, const vector<Part> &plan, const Engine *owner) {
    for (auto p : plan) {
        const Stage *source = owner ? owner->stages.at(stages.size()).get() : nullptr;
        stages.push_back(make_unique<Stage>(m, p, source));
        if (m.vision && !p.first)
            vision = make_unique<Vision>(*m.vision, stages.back()->backend.get(),
                                         owner ? owner->vision.get() : nullptr);
        if (m.draft && p.end == N)
            draft = make_unique<Draft>(m, stages.back()->backend.get(), stages.back()->w.at("output.weight"),
                                       owner ? owner->draft.get() : nullptr);
    }
}
void Engine::report() const {
    for (auto &stage : stages) {
        auto &m = stage->m;
        auto p = stage->part;
        ggml_backend_dev_props props{};
        ggml_backend_dev_get_props(ggml_backend_get_device(stage->backend.get()), &props);
        cout << "VRAM dev=" << p.gpu << " pci=" << (props.device_id ? props.device_id : "-")
             << " total=" << props.memory_total << " free=" << props.memory_free << " weights=" << p.weights
             << " drafter=" << (p.end == N ? m.draft_bytes : 0)
             << " vision_own=" << (p.first == 0 ? m.vision_bytes : 0) << " kv=" << p.cache
             << " prompt=" << p.scratch << " ctx=" << m.opt.ctx
             << " layers=" << p.first << "-" << p.end - 1 << endl;
    }
}
Engine::~Engine() = default;
void Engine::transfer_window(vector<uint8_t> &data, bool restore) {
    vector<Tensor> tensors;
    for (auto &s : stages) {
        if (s->m.slots(true) == s->m.slots(false))
            continue;
        for (int i = s->part.first; i < s->part.end; ++i)
            if (s->m.local[i]) {
                tensors.push_back(s->keys[i]);
                tensors.push_back(s->values[i]);
            }
    }
    if (draft)
        for (int i = 0; i < Draft::F; ++i) {
            tensors.push_back(draft->key[i]);
            tensors.push_back(draft->val[i]);
        }
    size_t bytes = 0;
    for (auto t : tensors)
        bytes += ggml_nbytes(t);
    if (restore)
        check(data.size() == bytes, "invalid Glimmer window checkpoint");
    else
        data.resize(bytes);
    size_t offset = 0;
    for (auto t : tensors) {
        if (restore)
            ggml_backend_tensor_set(t, data.data() + offset, 0, ggml_nbytes(t));
        else
            ggml_backend_tensor_get(t, data.data() + offset, 0, ggml_nbytes(t));
        offset += ggml_nbytes(t);
    }
}
vector<float> Engine::run(span<const int32_t> ids, int start, bool logits, bool verify,
                          span<const float> media) {
    check(media.empty() || media.size() == ids.size() * E, "bad media batch");
    auto &opt = stages.front()->m.opt;
    check(!ids.empty() && ids.size() <= size_t(opt.chunk) && start >= 0 &&
              ids.size() + start <= size_t(opt.ctx),
          "bad batch length");
    for (int id : ids)
        check(id >= 0 && id < V, "token out of range");
    Tensor prev = nullptr;
    for (auto &s : stages) {
        Stage::Lane lane{s.get(), start, int(ids.size())};
        s->compute(ids, span(&lane, 1), prev, logits && s->part.end == N, verify, media);
        prev = s->result;
    }
    if (!verify)
        commit(start, ids.size());
    if (!logits)
        return {};
    vector<float> out(V * (verify ? ids.size() : 1));
    ggml_backend_tensor_get(prev, out.data(), 0, out.size() * sizeof(float));
    check(all_of(out.begin(), out.end(), [](float v) { return isfinite(v); }), "nonfinite logits");
    return out;
}
vector<float> Engine::encode(int width, int height, int frames, span<const uint8_t> rgb) {
    check(bool(vision), "Glimmer vision requires --mmproj");
    return vision->encode(width, height, frames, rgb);
}
void Engine::decode(span<Decode *> group) {
    check(!group.empty(), "empty decode group");
    // Keep layouts stable when workers wake up in a different order.
    sort(group.begin(), group.end(), [](auto a, auto b) { return less<Engine *>{}(a->engine, b->engine); });
    Engine &leader = *group.front()->engine;
    const auto &opt = leader.stages.front()->m.opt;
    for (auto step : group)
        check(step->start >= 0 &&
                  (leader.draft ? step->count >= 1 && step->count <= opt.nmax : step->count == 0) &&
                  step->start + step->count + 1 <= opt.ctx && step->block.size() == 1 &&
                  step->block.front() >= 0 && step->block.front() < V,
              "bad decode block");
    if (leader.draft) {
        vector<Draft::Injection> pending;
        for (auto step : group) {
            if (!step->features.empty()) {
                int n = step->features.size() / (Draft::F * E);
                check(n > 0 && n <= step->start, "bad draft prefix length");
                pending.push_back({step->engine->draft.get(), step->features, step->start - n, n});
            }
        }
        if (!pending.empty()) {
            leader.draft->inject(pending);
            for (auto step : group)
                step->features.clear();
        }
        leader.draft->predict(group, opt.pmin);
    }
    if (group.size() == 1) {
        auto &step = *group.front();
        step.logits = leader.run(step.block, step.start, true, bool(leader.draft));
        return;
    }
    Tokens ids;
    for (auto step : group)
        ids.insert(ids.end(), step->block.begin(), step->block.end());
    Tensor prev = nullptr;
    vector<Stage::Lane> layout;
    for (size_t i = 0; i < leader.stages.size(); ++i) {
        auto &s = leader.stages[i];
        layout.clear();
        for (auto step : group)
            layout.push_back({step->engine->stages[i].get(), step->start, int(step->block.size())});
        s->compute(ids, layout, prev, s->part.end == N, true, {});
        prev = s->result;
    }
    // Workers resume independently. Save taps before the leader reuses its graph.
    auto features = leader.draft ? leader.capture(ids.size()) : vector<float>{};
    size_t off = 0;
    for (auto step : group) {
        const size_t n = step->block.size();
        step->logits.resize(n * V);
        ggml_backend_tensor_get(prev, step->logits.data(), off * V * sizeof(float), n * V * sizeof(float));
        check(all_of(step->logits.begin(), step->logits.end(), [](float v) { return isfinite(v); }),
              "nonfinite logits");
        if (leader.draft)
            step->features.assign(features.begin() + off * 5 * E, features.begin() + (off + n) * 5 * E);
        off += n;
    }
}
vector<float> Engine::capture(int n) {
    vector<float> features(size_t(n) * 5 * E), tmp(size_t(n) * E);
    for (auto &s : stages)
        for (int j = 0; j < 5; ++j)
            if (auto t = s->tap[j]) {
                ggml_backend_tensor_get(t, tmp.data(), 0, tmp.size() * sizeof(float));
                for (int i = 0; i < n; ++i)
                    copy_n(tmp.data() + i * E, E, features.data() + (5 * i + j) * E);
            }
    return features;
}
void Engine::commit(int pos, int n, span<const float> features) {
    if (!draft || !n)
        return;
    vector<float> local;
    if (features.empty()) {
        local = capture(n);
        features = local;
    }
    Draft::Injection lane{draft.get(), features, pos, n};
    draft->inject(span(&lane, 1));
}
} // namespace glimmer
