#include "step5_pack.hpp"
#include "step5_cache.hpp"
#include "maya/artifact/gguf_reader.hpp"

#include <cmath>
#include <fstream>
#include <limits>
#include <numeric>
#include <regex>

namespace step5 {
namespace fs = std::filesystem;
using maya::GgufFile;
using maya::MetaType;

static void require(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error(why);
}
static double number(const GgufFile& f, const std::string& k, double def = 0) {
    auto* v = f.get(k);
    if (!v) return def;
    require(v->is_num() && std::isfinite(v->num()), "invalid " + k);
    return v->num();
}
static int integer(const GgufFile& f, const std::string& k, int def = 0) {
    const double n = number(f, k, def);
    require(n >= -1 && n <= INT32_MAX && std::floor(n) == n, "invalid " + k);
    return int(n);
}
static std::string string(const GgufFile& f, const std::string& k) {
    auto* v = f.get(k);
    return v && v->type == MetaType::STRING ? v->s : "";
}
static std::vector<double> bands(const GgufFile& f, const std::string& k, int n, double def) {
    maya::MetaValue v;
    if (!f.get_full(k, v)) return std::vector<double>(n, def);
    if (v.is_num()) return std::vector<double>(n, v.num());
    require(v.type == MetaType::ARRAY && v.items.size() == size_t(n), "wrong layer count for " + k);
    std::vector<double> r;
    for (const auto& x : v.items) {
        require(x.is_num() && std::isfinite(x.num()), "invalid " + k);
        r.push_back(x.num());
    }
    return r;
}
static std::vector<fs::path> part_paths(const fs::path& first, int count) {
    if (count == 1) return {first};
    const std::string name = first.filename().string();
    const std::regex split(R"((.*)-00001-of-([0-9]{5})(\.gguf))");
    std::smatch m;
    require(std::regex_match(name, m, split) && std::stoi(m[2]) == count,
            "select the first GGUF shard (-00001-of-NNNNN.gguf)");
    std::vector<fs::path> parts;
    for (int i = 1; i <= count; ++i) {
        char num[16];
        std::snprintf(num, sizeof(num), "%05d", i);
        parts.push_back(first.parent_path() / (m[1].str() + "-" + num + "-of-" + m[2].str() + m[3].str()));
    }
    return parts;
}
const Tensor* Pack::find(const std::string& name) const {
    auto it = tensors.find(name);
    return it == tensors.end() ? nullptr : &it->second;
}
const Tensor& Pack::get(const std::string& name) const {
    auto* t = find(name);
    require(t != nullptr, "missing tensor " + name);
    return *t;
}
Pack::Pack(const fs::path& first, const fs::path& drafter) {
    shards.emplace_back(std::make_unique<GgufFile>(first.string()));
    const auto& root = *shards.front();
    require(string(root, "general.architecture") == "step35", "Step-5 requires GGUF architecture step35");
    const int part_count = integer(root, "split.count", 1);
    require(part_count >= 1 && part_count <= 99999, "invalid split.count");
    paths = part_paths(first, part_count);
    for (int i = 1; i < part_count; ++i) shards.emplace_back(std::make_unique<GgufFile>(paths[i].string()));

    const auto n = [&](const char* k, int def = 0) { return integer(root, std::string("step35.") + k, def); };
    const auto f = [&](const char* k, double def = 0) { return number(root, std::string("step35.") + k, def); };
    int total = n("block_count");
    mtp = n("nextn_predict_layers");
    trunk = total - mtp;
    embd = n("embedding_length");
    experts = n("expert_count");
    used = n("expert_used_count");
    window = n("attention.sliding_window");
    key_dim = n("attention.key_length");
    value_dim = n("attention.value_length", key_dim);
    context = n("context_length");
    shared = n("expert_shared_feed_forward_length");
    eps = float(f("attention.layer_norm_rms_epsilon"));
    expert_scale = float(f("expert_weights_scale", 1));
    normalize_experts = f("expert_weights_norm", 1) != 0;
    bos = integer(root, "tokenizer.ggml.bos_token_id", -1);
    eos = integer(root, "tokenizer.ggml.eos_token_id", -1);
    require(trunk > 0 && total <= 512 && (mtp == 0 || mtp == 3) && embd > 0 && embd <= 16384 &&
            key_dim == 192 && value_dim == key_dim && context > 0 && window == 512 && eps > 0 &&
            experts >= used && used >= 0 && used <= 16 && experts <= 1024, "unsupported Step-5 geometry");
    auto head = bands(root, "step35.attention.head_count", total, 0);
    auto kv_head = bands(root, "step35.attention.head_count_kv", total, 0);
    auto swa = bands(root, "step35.attention.sliding_window_pattern", total, -1);
    auto exp_ff = bands(root, "step35.expert_feed_forward_length", total, 0);
    auto exp_clamp = bands(root, "step35.swiglu_clamp_exp", total, 0);
    auto sh_clamp = bands(root, "step35.swiglu_clamp_shexp", total, 0);
    require(string(root, "step35.rope.scaling.type").empty() ||
            string(root, "step35.rope.scaling.type") == "llama3", "unsupported Step-5 RoPE scaling type");
    auto add = [&](int i, const maya::TensorInfo& t) {
        const auto& shard = *shards[i];
        // K-quants and IQ experts reuse the shared CUDA kernels and ggml CPU rows.
        require(t.type == 0 || t.type == 1 || t.type == 8 || t.type == 10 || t.type == 11 || t.type == 12 ||
                t.type == 13 || t.type == 14 || t.type == 16 || t.type == 21 || t.type == 30,
                t.name + ": unsupported " + t.type_name() + " in " + paths[i].string());
        int block, size;
        require(t.shape.size() >= 1 && t.shape.size() <= 3 && maya::block_geometry(t.type, block, size) &&
                t.shape[0] % block == 0, t.name + ": invalid dimensions or row block size");
        uint64_t row = t.shape[0] / block;
        require(row <= UINT64_MAX / size, t.name + ": row size overflows");
        row *= size;
        uint64_t len = row;
        for (auto d : t.shape) require(d > 0 && d <= INT32_MAX, t.name + ": invalid dimension");
        for (size_t j = 1; j < t.shape.size(); ++j) {
            require(len <= UINT64_MAX / t.shape[j], t.name + ": size overflows");
            len *= t.shape[j];
        }
        require(shard.data_start() <= shard.file_size() &&
                t.offset <= shard.file_size() - shard.data_start() &&
                len <= shard.file_size() - shard.data_start() - t.offset,
                paths[i].string() + ": " + t.name + " extends past the end of the GGUF");
        auto [it, ok] = tensors.emplace(t.name, Tensor{shard.tensor_data(t), row, len, shard.data_start() + t.offset,
                                                       int(t.type), i, t.shape});
        require(ok, "duplicate tensor " + t.name);
    };
    uint64_t count = 0;
    for (int i = 0; i < part_count; ++i) {
        const auto& shard = *shards[i];
        require(integer(shard, "split.count", 1) == part_count && integer(shard, "split.no") == i,
                paths[i].string() + ": incorrect split metadata");
        for (const auto& t : shard.tensors()) add(i, t);
        count += shard.tensors().size();
    }
    require(number(root, "split.tensors.count", double(count)) == double(count), "tensor count does not match shard set");
    if (!drafter.empty()) {
        require(mtp == 3, "the target does not declare the three Step-5 MTP blocks");
        paths.push_back(drafter);
        shards.emplace_back(std::make_unique<GgufFile>(drafter.string()));
        const auto& d = *shards.back();
        require(string(d, "general.architecture") == "step35" && integer(d, "split.count", 1) == 1 &&
                integer(d, "step35.nextn_predict_layers") == mtp && integer(d, "step35.embedding_length") == embd &&
                integer(d, "step35.block_count") == total && !d.find("blk.0.attn_norm.weight"),
                "external drafter must be a compatible Step-5 MTP-only GGUF");
        for (int i = trunk; i < total; ++i) {
            auto b = "blk." + std::to_string(i) + ".";
            for (auto it = tensors.lower_bound(b); it != tensors.end() && it->first.rfind(b, 0) == 0;)
                it = tensors.erase(it);
        }
        for (const auto& t : d.tensors()) {
            for (int i = trunk; i < total; ++i) {
                if (t.name.rfind("blk." + std::to_string(i) + ".", 0) == 0) {
                    add(part_count, t);
                    break;
                }
            }
        }
        for (const auto& name : {"token_embd.weight", "output.weight", "output_norm.weight", "rope_freqs.weight"}) {
            if (const auto* t = d.find(name)) {
                auto named = *t;
                named.name = std::string("draft.") + name;
                add(part_count, named);
            }
        }
    }

    auto need = [&](const std::string& k, const std::vector<uint64_t>& dims, bool optional = false, bool f32 = false) {
        const auto* t = find(k);
        if (!t && optional) return t;
        require(t && t->shape == dims, k + ": missing or incompatible shape");
        require(!f32 || t->type == 0, k + ": expected F32");
        return t;
    };
    const uint64_t e = embd;
    const auto& token = get("token_embd.weight");
    require(token.shape.size() == 2 && token.shape[0] == e, "incompatible token_embd.weight");
    vocab = int(token.shape[1]);
    require(vocab >= 2 && vocab <= 1048576 && bos < vocab && eos < vocab, "invalid vocabulary");
    need("output_norm.weight", {e}, false, true);
    need("output.weight", {e, uint64_t(vocab)});
    need("draft.token_embd.weight", {e, uint64_t(vocab)}, true);
    need("draft.output.weight", {e, uint64_t(vocab)}, true);
    need("draft.output_norm.weight", {e}, true, true);
    const auto frequencies = [&](const std::string& name) {
        if (const auto* t = find(name))
            require(t->shape.size() == 1 && t->shape[0] >= uint64_t(n("rope.dimension_count")) / 2 &&
                    t->type == 0, name + ": invalid frequency factors");
    };
    frequencies("rope_freqs.weight");
    frequencies("draft.rope_freqs.weight");

    int csa = 0, mtp_count = 0;
    for (int i = 0; i < total; ++i) {
        const bool draft = i >= trunk;
        std::string prefix = "blk." + std::to_string(i) + ".";
        const bool present = find(prefix + "attn_norm.weight") != nullptr;
        if (draft && !present) continue;
        require(head[i] >= 1 && head[i] <= 128 && std::floor(head[i]) == head[i] &&
                kv_head[i] >= 1 && kv_head[i] <= head[i] && std::floor(kv_head[i]) == kv_head[i] &&
                int(head[i]) % int(kv_head[i]) == 0 && (swa[i] == 0 || swa[i] == 1),
                prefix + "unsupported head layout");
        const uint64_t h = uint64_t(head[i]), kh = uint64_t(kv_head[i]), d = key_dim;
        const bool sliding = swa[i] != 0;
        require(!draft || sliding, prefix + "MTP requires sliding attention");
        require(sliding || kh == 4, prefix + "CSA requires four KV groups");
        const int rope = n(sliding ? "rope.dimension_count_swa" : "rope.dimension_count");
        const float theta = float(f(sliding ? "rope.freq_base_swa" : "rope.freq_base"));
        require(rope > 0 && rope <= key_dim && rope % 2 == 0 && theta > 0, prefix + "invalid RoPE");
        const bool moe = find(prefix + "ffn_gate_inp.weight") != nullptr;
        const auto ff = moe ? exp_ff[i] : n("feed_forward_length");
        require(ff > 0 && ff <= 65536 && std::floor(ff) == ff, prefix + "unsupported FFN width");
        Layer l{int(h), int(kh), rope, int(ff), sliding, moe, theta, float(exp_clamp[i]), float(sh_clamp[i]), {}};
        auto w = [&](const std::string& name, const std::vector<uint64_t>& dims, bool optional = false, bool f32 = false) {
            if (const auto* t = need(prefix + name, dims, optional, f32)) l.weights.emplace(name, t);
        };
        w("attn_norm.weight", {e}, false, true);
        w("attn_q_norm.weight", {d}, true, true);
        w("attn_k_norm.weight", {d}, true, true);
        w("attn_q.weight", {e, d*h});
        w("attn_k.weight", {e, d*kh});
        w("attn_v.weight", {e, d*kh});
        w("attn_output.weight", {d*h, e});
        w("attn_gate.weight", {e, h}, true);
        w("ffn_norm.weight", {e}, false, true);
        if (!sliding) {
            ++csa;
            w("indexer.q_proj.weight", {e, 4096});
            w("indexer.k_proj.weight", {e, 256});
            w("indexer.z_proj.weight", {e, 256});
            w("indexer.proj.weight", {e, 16});
            w("indexer.q_norm.weight", {256}, false, true);
            w("indexer.k_norm.weight", {256}, false, true);
            w("indexer.k_norm.bias", {256}, false, true);
            need(prefix + "attn_ssmax_s", {h}, false, true);
        }
        auto ffn = [&](const std::string& suffix, uint64_t width, bool routed) {
            std::vector<uint64_t> gu{e, width}, down{width, e};
            if (routed) { gu.push_back(experts); down.push_back(experts); }
            w("ffn_gate" + suffix + ".weight", gu);
            w("ffn_up" + suffix + ".weight", gu);
            w("ffn_down" + suffix + ".weight", down);
        };
        if (moe) {
            require(experts > 0 && used > 0 && shared > 0, prefix + "invalid MoE geometry");
            w("ffn_gate_inp.weight", {e, uint64_t(experts)});
            w("exp_probs_b.bias", {uint64_t(experts)}, true, true);
            ffn("_exps", uint64_t(ff), true);
            ffn("_shexp", uint64_t(shared), false);
        } else {
            ffn("", uint64_t(ff), false);
        }
        if (draft) {
            ++mtp_count;
            w("nextn.eh_proj.weight", {2*e, e});
            w("nextn.enorm.weight", {e}, false, true);
            w("nextn.hnorm.weight", {e}, false, true);
            w("nextn.embed_tokens.weight", {e, uint64_t(vocab)}, true);
            w("nextn.shared_head_head.weight", {e, uint64_t(vocab)}, true);
            w("nextn.shared_head_norm.weight", {e}, true, true);
        }
        layers.push_back(std::move(l));
    }
    require(csa > 0 && (trunk != 92 || csa == 23), "Step-5 CSA indexer is absent or incomplete");
    require(mtp_count == 0 || mtp_count == mtp, "incomplete Step-5 MTP chain");
    require(drafter.empty() || mtp_count == mtp, "the external drafter is missing its trained MTP blocks");
    has_mtp = mtp_count > 0;
}
Pack::~Pack() = default;

uint64_t Pack::identity() const {
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < paths.size(); ++i) {
        // Preserve the profile across symlink relocation and device reordering.
        const auto s = paths[i].filename().string() + ":" + std::to_string(shards[i]->file_size()) + ":" +
            std::to_string(fs::last_write_time(paths[i]).time_since_epoch().count());
        for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; }
    }
    return h;
}

uint64_t cache_bytes(const Pack& p, const Layer& l, int context, int chunk, bool q8, bool csa) {
    const uint64_t slots = l.sliding ? std::min(context, p.window + chunk + 3) : context;
    const uint64_t row = q8 ? uint64_t(p.key_dim / 32) * 34 : uint64_t(p.key_dim) * 2;
    return slots * l.kv_heads * 2 * row +
           (csa && !l.sliding ? csa_cache_bytes(context, chunk) : 0);
}

std::vector<Placement> place(const std::vector<LayerCost>& layers, const std::vector<DeviceRoom>& devices,
                             const std::vector<int>& layer_starts) {
    // Search contiguous splits. The resident fraction is estimated per segment; CPU work
    // dominates the score when there is no place for its experts. Nothing is allocated here.
    const size_t n = layers.size(), groups = devices.size();
    require(groups && groups <= n, "need one or more layers per selected GPU");
    std::vector<size_t> starts(groups+1);
    starts.back()=n;
    if(!layer_starts.empty()){
        require(layer_starts.size()==groups-1,"--layer-split needs one start layer per GPU after the first");
        for(size_t d=1;d<groups;++d){
            const int layer=layer_starts[d-1];
            require(layer>0&&size_t(layer)>starts[d-1]&&size_t(layer)<n,
                    "--layer-split boundaries must increase and stay inside the target layers");
            starts[d]=size_t(layer);
        }
    } else {
        struct Cell { double cost = std::numeric_limits<double>::infinity(); size_t begin = 0; };
        std::vector<std::vector<Cell>> dp(groups + 1, std::vector<Cell>(n + 1));
        dp[0][0].cost = 0;
        const double rate = std::accumulate(devices.begin(), devices.end(), 0.0,
                                           [](double s, const auto& d) { return s + d.rate; });
        for (size_t d = 0; d < groups; ++d) {
            require(devices[d].rate > 0 && std::isfinite(devices[d].rate), "invalid GPU rate");
            for (size_t end = d + 1; end <= n - (groups-d-1); ++end) {
                uint64_t fixed = 0, expert = 0;
                for (size_t b = end; b > d;) {
                    const auto& l = layers[--b];
                    fixed += l.fixed;
                    expert += l.expert * l.count;
                    if (fixed > devices[d].free) break;
                    const auto kept = std::min(devices[d].free-fixed, expert);
                    const double ideal = n * devices[d].rate / rate;
                    const double imbalance = (end - b) - ideal;
                    const double cost = dp[d][b].cost + double(expert-kept) / (1ull<<30) + 0.02 * imbalance * imbalance;
                    if (cost < dp[d+1][end].cost) dp[d+1][end] = {cost, b};
                }
            }
        }
        require(std::isfinite(dp[groups][n].cost), "dense weights and KV do not fit; use a smaller context, chunk or more GPUs");
        for(size_t d=groups;d>0;--d)starts[d-1]=dp[d][starts[d]].begin;
    }
    std::vector<Placement> plan(n);
    for(size_t d=1;d<=groups;++d){
        const size_t b=starts[d-1],end=starts[d];
        uint64_t space = devices[d-1].free, total = 0;
        for (size_t i = b; i < end; ++i) {
            require(layers[i].fixed<=space,"dense weights and KV do not fit the requested layer split");
            space -= layers[i].fixed;
            total += layers[i].count * layers[i].expert;
        }
        const double ratio = total ? std::min(1.0, double(space) / total) : 0;
        for (size_t i = b; i < end; ++i) {
            const auto& l = layers[i];
            int k = l.expert ? int(std::min<uint64_t>(uint64_t(l.count * ratio), space / l.expert)) : 0;
            plan[i] = {int(d-1), k};
            space -= k * l.expert;
        }
        for (size_t i = b; i < end && space; ++i) {
            const auto& l = layers[i];
            if (l.expert) {
                int extra = int(std::min<uint64_t>(l.count-plan[i].residents, space/l.expert));
                plan[i].residents += extra;
                space -= extra * l.expert;
            }
        }
    }
    return plan;
}

} // namespace step5
