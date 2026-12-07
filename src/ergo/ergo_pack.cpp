#include "ergo_pack.hpp"

#include <charconv>
#include <fstream>

#include <cmath>
#include <cstdio>
#include <regex>

namespace ergo {
namespace fs = std::filesystem;
namespace {
using MT = maya::MetaType;

const maya::MetaValue& meta(const maya::GgufFile& f, std::string_view k) {
    if (const auto* v = f.get(std::string(k))) return *v;
    throw std::runtime_error("missing GGUF metadata " + std::string(k));
}
uint64_t unsigned_value(const maya::MetaValue& v, const std::string& k) {
    switch (v.type) {
        case MT::U8: case MT::U16: case MT::U32: case MT::U64: return v.u;
        case MT::I8: case MT::I16: case MT::I32: case MT::I64:
            if (v.u <= uint64_t(INT64_MAX)) return v.u;
            break;
        default: break;
    }
    throw std::runtime_error("expected nonnegative integer for " + k);
}
uint64_t u(const maya::GgufFile& f, const std::string& k) { return unsigned_value(meta(f, k), k); }
int dim(const maya::GgufFile& f, const std::string& k, int lo = 1, int hi = 1 << 20) {
    auto x = u(f, "ergo." + k);
    if (x < uint64_t(lo) || x > uint64_t(hi)) throw std::runtime_error("unsupported value for ergo." + k);
    return static_cast<int>(x);
}
float number(const maya::GgufFile& f, const std::string& k) {
    const auto& v = meta(f, "ergo." + k);
    const auto x = static_cast<float>(v.num());
    if (!v.is_num() || !std::isfinite(x) || x <= 0) throw std::runtime_error("invalid ergo." + k);
    return x;
}
uint64_t mul(uint64_t a, uint64_t b, const std::string& name) {
    if (a && b > UINT64_MAX / a) throw std::runtime_error("tensor size overflow for " + name);
    return a * b;
}
bool matrix_type(int t) {
    switch (t) {
        case 0: case 1: case 8: case 10: case 12: case 13: case 14: case 16: case 18: case 22: case 30:
        case magnitude_fp8_type: return true;
        default: return false;
    }
}
} // namespace

Pack::Pack(const fs::path& first, const fs::path& basis_path) {
    const auto open = [&](const fs::path& path) {
        try {
            shards.push_back(std::make_unique<maya::GgufFile>(path.string()));
        } catch (const std::exception& e) {
            throw std::runtime_error(path.string() + ": " + e.what());
        }
        paths.push_back(path);
    };
    open(first);
    const auto& root = *shards.front();
    if (meta(root, "general.architecture").s != "ergo")
        throw std::runtime_error(first.string() + ": expected GGUF architecture ergo");
    const auto* count_key = root.get("split.count");
    const auto count = count_key ? unsigned_value(*count_key, "split.count") : 1;
    if (!count || count > 99999) throw std::runtime_error("invalid split.count");
    const auto* shard_no = root.get("split.no");
    if (count > 1 || shard_no) {
        if (u(root, "split.no") != 0) throw std::runtime_error("pass the first Ergo GGUF shard");
    }
    if (count > 1) {
        const auto name = first.filename().string();
        static const std::regex split(R"((.*)-00001-of-([0-9]{5})\.gguf)", std::regex::icase);
        std::smatch m;
        if (!std::regex_match(name, m, split) || std::stoul(m[2].str()) != count)
            throw std::runtime_error("first shard name does not match split.count: " + name);
        for (unsigned i = 2; i <= count; ++i) {
            char suffix[32];
            std::snprintf(suffix, sizeof suffix, "-%05u-of-%05u.gguf", i, unsigned(count));
            open(first.parent_path() / (m[1].str() + suffix));
        }
    }
    const auto* recipes_version = root.get("ergo.operand_recipe.version");
    const bool magnitude = recipes_version && unsigned_value(*recipes_version,"ergo.operand_recipe.version")==1;
    if (recipes_version && !magnitude) throw std::runtime_error("unknown Ergo operand recipe version");
    const auto* basis = root.get("magnitude.input_basis.kind");
    if (basis) {
        if (!magnitude || basis->type!=MT::STRING || basis->s!="rht256" || u(root,"magnitude.input_basis.version")!=1)
            throw std::runtime_error("unsupported Magnitude Ergo input basis");
        uses_rht256 = true;
        rht_seed = u(root,"magnitude.input_basis.seed");
    }
    for (size_t i = 0; i < shards.size(); ++i) {
        const auto& f = *shards[i];
        if (const auto* a = f.get("general.architecture"); a && a->s != "ergo")
            throw std::runtime_error("unexpected architecture in " + paths[i].string());
        if (count > 1 && (u(f, "split.no") != i || u(f, "split.count") != count ||
                          u(f, "split.tensors.count") != u(root, "split.tensors.count")))
            throw std::runtime_error("inconsistent shard metadata in " + paths[i].string());
        const auto* align_key = f.get("general.alignment");
        const auto align = align_key ? unsigned_value(*align_key, "general.alignment") : uint64_t(32);
        if (!align || (align & (align - 1)) || align > 65536)
            throw std::runtime_error("invalid general.alignment in " + paths[i].string());
        std::vector<const Tensor*> ranges;
        for (const auto& t : f.tensors()) {
            int block = 0, block_bytes = 0;
            if (magnitude && (t.type==magnitude_fp8_type || t.type==magnitude_scale_type))
                block = block_bytes = 1;
            else if (!maya::block_geometry(t.type, block, block_bytes))
                throw std::runtime_error(t.name + ": unsupported GGUF storage type " + std::to_string(t.type));
            if (!t.shape[0] || t.shape[0] % uint64_t(block))
                throw std::runtime_error(t.name + ": GGUF row is not aligned to its quantization block");
            const uint64_t row = mul(t.shape[0] / uint64_t(block), uint64_t(block_bytes), t.name);
            uint64_t n = row;
            for (size_t d = 1; d < t.shape.size(); ++d) {
                if (!t.shape[d]) throw std::runtime_error(t.name + ": zero dimension");
                n = mul(n, t.shape[d], t.name);
            }
            if (t.offset % align || f.data_start() > f.file_size() ||
                t.offset > f.file_size() - f.data_start() || n > f.file_size() - f.data_start() - t.offset)
                throw std::runtime_error(t.name + ": unaligned or truncated tensor in " + paths[i].string());
            auto [it, ok] = tensors.emplace(t.name, Tensor{&t, &f, i, row, n});
            if (!ok) throw std::runtime_error(t.name + ": duplicate tensor in " + paths[i].string());
            ranges.push_back(&it->second);
            if (bytes > UINT64_MAX - n) throw std::runtime_error("total tensor size overflow");
            bytes += n;
        }
        std::ranges::sort(ranges, {}, [](const Tensor* t) { return t->info->offset; });
        for (size_t j = 1; j < ranges.size(); ++j)
            if (ranges[j-1]->info->offset + ranges[j-1]->bytes > ranges[j]->info->offset)
                throw std::runtime_error(ranges[j]->info->name + ": overlapping tensor in " + paths[i].string());
    }
    if (count > 1 && tensors.size() != u(root, "split.tensors.count"))
        throw std::runtime_error("split.tensors.count does not match the assembled tensor directory");

    if (magnitude) {
        maya::MetaValue names, recipes;
        if (!root.get_full("ergo.operand_recipe.tensors",names) ||
            !root.get_full("ergo.operand_recipe.recipes",recipes) ||
            names.type!=MT::ARRAY || recipes.type!=MT::ARRAY ||
            names.elem!=MT::STRING || recipes.elem!=MT::STRING || names.items.size()!=recipes.items.size())
            throw std::runtime_error("invalid Magnitude Ergo operand recipes");
        for (size_t i = 0; i < names.items.size(); ++i) {
            const auto it = tensors.find(names.items[i].s);
            if (recipes.items[i].s!="mxfp8_e4m3_b32_ue8m0_nearest" ||
                it==tensors.end() || it->second.type()!=magnitude_fp8_type)
                throw std::runtime_error(names.items[i].s+": unsupported Magnitude Ergo operand recipe");
        }
        for (auto& [name,t] : tensors) {
            if (t.type()!=magnitude_fp8_type) continue;
            const auto& shape = t.info->shape;
            if (shape.size()!=2 || shape[0]%magnitude_scale_block || !name.ends_with(".weight"))
                throw std::runtime_error(name+": invalid Magnitude MXFP8 matrix");
            const auto scales = tensors.find(name.substr(0,name.size()-7)+".scale");
            if (scales==tensors.end() || scales->second.type()!=magnitude_scale_type ||
                scales->second.info->shape!=std::vector<uint64_t>{shape[0]/magnitude_scale_block,shape[1]})
                throw std::runtime_error(name+": missing or invalid UE8M0 scale tensor");
            t.scales = &scales->second;
            uses_mxfp8 = true;
        }
    }

    const int n = dim(root, "block_count", 1, 512);
    max_context = dim(root, "context_length", 1, 1 << 24);
    embd = dim(root, "embedding_length", 1, 65536);
    heads = dim(root, "attention.head_count", 1, 1024);
    kv_heads = dim(root, "attention.head_count_kv", 1, heads);
    head_dim = dim(root, "attention.key_length", 2, 1024);
    if ((root.get("ergo.attention.value_length") && head_dim != dim(root, "attention.value_length")) ||
        heads % kv_heads != 0)
        throw std::runtime_error("Ergo requires matching K/V widths and integral GQA groups");
    rope_dim = root.get("ergo.rope.dimension_count") ? dim(root, "rope.dimension_count", 2, head_dim) : head_dim;
    if (rope_dim % 2) throw std::runtime_error("RoPE dimension must be even");
    window = dim(root, "attention.sliding_window", 1, max_context);
    epsilon = number(root, "attention.layer_norm_rms_epsilon");
    rope_base = number(root, "rope.freq_base");
    dense_lead = dim(root, "leading_dense_block_count", 0, n);
    dense_ff = dim(root, "feed_forward_length");
    expert_ff = dim(root, "expert_feed_forward_length");
    shared_ff = dim(root, "expert_shared_feed_forward_length");
    // A scalar broadcasts for the original Ergo GGUFs. Compact stores an
    // exact routed expert count per layer, including the leading dense layer.
    std::vector<int> layer_experts(size_t(n),0);
    const std::string count_key_name = "ergo.expert_count";
    if (const auto& values = meta(root,count_key_name); values.type == MT::ARRAY) {
        if (values.count != uint64_t(n))
            throw std::runtime_error("ergo.expert_count must have one integer per layer");
        maya::MetaValue full;
        root.get_full(count_key_name,full);
        for (int i = 0; i < n; ++i) {
            const auto count = unsigned_value(full.items[size_t(i)],count_key_name);
            if (count > 4096) throw std::runtime_error("unsupported value for ergo.expert_count at layer "+std::to_string(i));
            if (i >= dense_lead) {
                layer_experts[size_t(i)] = int(count);
                experts = std::max(experts,int(count));
            }
        }
    } else {
        experts = dim(root,"expert_count",1,4096);
        std::fill(layer_experts.begin()+dense_lead,layer_experts.end(),experts);
    }
    top_k = dim(root,"expert_used_count",1,4096);
    for (int i = dense_lead; i < n; ++i) {
        const int count = layer_experts[size_t(i)];
        if (count < top_k)
            throw std::runtime_error("ergo.expert_used_count exceeds ergo.expert_count at layer "+std::to_string(i));
        routed_experts += size_t(count);
    }
    if (top_k > experts) throw std::runtime_error("unsupported value for ergo.expert_used_count");
    expert_scale = number(root, "expert_weights_scale");
    const auto& norm = meta(root, "ergo.expert_weights_norm");
    if (norm.type != MT::BOOL) throw std::runtime_error("ergo.expert_weights_norm must be a bool");
    expert_normalize = norm.u;
    if (root.get("ergo.expert_gating_func") && u(root, "ergo.expert_gating_func") != 2 &&
        u(root, "ergo.expert_gating_func") != 0)
        throw std::runtime_error("Ergo requires sigmoid routing");
    if (root.get("ergo.expert_shared_count") && u(root, "ergo.expert_shared_count") != 1)
        throw std::runtime_error("Ergo requires one shared expert");

    const auto& tokens = meta(root, "tokenizer.ggml.tokens");
    if (tokens.type != MT::ARRAY || tokens.elem != MT::STRING || !tokens.count || tokens.count > (1u << 20))
        throw std::runtime_error("invalid tokenizer.ggml.tokens");
    vocab = static_cast<int>(tokens.count);
    embedding = &require("token_embd.weight", {uint64_t(embd), uint64_t(vocab)});
    output_norm = &require("output_norm.weight", {uint64_t(embd)}, true);
    output = &require("output.weight", {uint64_t(embd), uint64_t(vocab)});

    maya::MetaValue swa;
    const bool has_pattern = root.get_full("ergo.attention.sliding_window_pattern", swa);
    if (has_pattern && swa.type != MT::ARRAY)
        throw std::runtime_error("unsupported Ergo sliding window pattern encoding");
    if (has_pattern && (swa.elem != MT::BOOL || swa.count != uint64_t(n)))
        throw std::runtime_error("Ergo sliding window pattern must have one bool per layer");

    const uint64_t e = uint64_t(embd), head = uint64_t(head_dim);
    const uint64_t q = uint64_t(heads) * head, kv = uint64_t(kv_heads) * head;
    const uint64_t ff = uint64_t(expert_ff), sh = uint64_t(shared_ff);
    for (int i = 0; i < n; ++i) {
        Layer l;
        l.experts = layer_experts[size_t(i)];
        const std::string p = "blk." + std::to_string(i) + ".";
        const auto get = [&](std::string_view suffix, std::initializer_list<uint64_t> shape, bool vec = false,
                             std::string_view alternate = {}) {
            std::string name = p+std::string(suffix);
            if (magnitude && !alternate.empty() && !tensors.contains(name)) name = p+std::string(alternate);
            const auto& t = require(name,shape,vec);
            l.fixed_bytes += t.stored_bytes();
            return &t;
        };
        l.attn_norm = get("attn_norm.weight", {e}, true);
        l.attn_post = get("post_attention_norm.weight", {e}, true);
        l.attn_resid = get("attn_resid_scale.weight", {e}, true, "post_attention_res_scale.weight");
        l.raw_attn_gate = l.attn_resid->info->name.ends_with(".post_attention_res_scale.weight");
        if (tensors.contains(p + "attn_qkv.weight")) {
            l.qkv = get("attn_qkv.weight", {e, q + 2 * kv});
        } else {
            l.q = get("attn_q.weight", {e, q});
            l.k = get("attn_k.weight", {e, kv});
            l.v = get("attn_v.weight", {e, kv});
        }
        l.attn_out = get("attn_output.weight", {q, e});
        l.q_norm = get("attn_q_norm.weight", {head}, true);
        l.k_norm = get("attn_k_norm.weight", {head}, true);
        l.ffn_norm = get("ffn_norm.weight", {e}, true);
        l.ffn_post = get("post_ffw_norm.weight", {e}, true);
        l.ffn_resid = get("ffn_resid_scale.weight", {e}, true, "post_ffw_res_scale.weight");
        l.raw_ffn_gate = l.ffn_resid->info->name.ends_with(".post_ffw_res_scale.weight");
        l.swa = has_pattern ? bool(swa.items[size_t(i)].u) : (i % 4 != 3);
        if (i < dense_lead) {
            l.up = get("ffn_up.weight", {e, uint64_t(dense_ff)});
            l.down = get("ffn_down.weight", {uint64_t(dense_ff), e});
        } else {
            const uint64_t n_exp = uint64_t(l.experts);
            l.router = get("ffn_gate_inp.weight", {e, n_exp});
            l.bias = get("exp_probs_b.bias", {n_exp}, true);
            const auto routed = [&](std::string role, std::initializer_list<uint64_t> shape) -> const Tensor* {
                const auto plain = p+"ffn_"+role+"_exps.weight";
                const auto rotated = p+"ffn_"+role+"_exps.rht256.weight";
                if (auto t = tensors.find(rotated); t!=tensors.end()) {
                    if (!uses_rht256 || tensors.contains(plain) || shape.begin()[0]%256)
                        throw std::runtime_error(rotated+": inconsistent RHT256 metadata or matrix shape");
                    t->second.rht256 = true;
                    return &require(rotated,shape);
                }
                return &require(plain,shape);
            };
            l.up_exps = routed("up",{e, ff, n_exp});
            l.down_exps = routed("down",{ff, e, n_exp});
            if (l.up_exps->scales || l.down_exps->scales)
                throw std::runtime_error(p+": split-scale routed experts are not supported");
            l.expert_bytes = l.up_exps->expert_bytes() + l.down_exps->expert_bytes();
            routed_bytes += l.up_exps->bytes + l.down_exps->bytes;
            l.exp_norm = get("ffn_post_exp_norm.weight", {e, n_exp}, true, "ffn_exp_out_norm.weight");
            l.up = get("ffn_up_shexp.weight", {e, sh});
            l.down = get("ffn_down_shexp.weight", {sh, e});
            l.shared_norm = get("ffn_post_shexp_norm.weight", {e}, true, "ffn_shexp_out_norm.weight");
        }
        layers.push_back(l);
    }

    if (uses_rht256) {
        if (basis_path.empty())
            throw std::runtime_error("Magnitude RHT256 needs --rht-basis for these exact weights");
        std::ifstream in(basis_path);
        std::string magic;
        int version = 0;
        uint64_t seed = 0;
        if (!(in >> magic >> version >> seed) || magic!="MAYA-ERGO-RHT256" || version!=1 || seed!=rht_seed)
            throw std::runtime_error(basis_path.string()+": invalid or mismatched Ergo RHT256 header");
        for (std::string name, fingerprint, signs; in >> name;) {
            if (!(in >> fingerprint >> signs))
                throw std::runtime_error(name+": incomplete RHT256 basis record");
            auto it = tensors.find(name);
            if (it==tensors.end() || !it->second.rht256 || !it->second.basis_signs.empty())
                throw std::runtime_error(name+": unexpected or duplicate RHT256 record");
            auto& t = it->second;
            uint64_t sig=0xcbf29ce484222325ULL, actual=0;
            for (size_t j=0; j<std::min<uint64_t>(4096,t.bytes); ++j)
                sig=(sig ^ t.data()[j])*0x100000001b3ULL;
            const auto [end,ec]=std::from_chars(fingerprint.data(),fingerprint.data()+fingerprint.size(),actual,16);
            if (fingerprint.size()!=16 || ec!=std::errc{} || end!=fingerprint.data()+fingerprint.size() || sig!=actual)
                throw std::runtime_error(name+": RHT256 record belongs to different weights");
            if (signs.size()!=t.info->shape[0]/4)
                throw std::runtime_error(name+": invalid RHT256 sign count");
            t.basis_signs.resize(signs.size()/2);
            for (size_t j=0; j<t.basis_signs.size(); ++j) {
                unsigned v=0;
                const char* at = signs.data()+2*j;
                const auto [last,error]=std::from_chars(at,at+2,v,16);
                if (error!=std::errc{} || last!=at+2) throw std::runtime_error(name+": malformed RHT256 signs");
                t.basis_signs[j]=static_cast<uint8_t>(v);
            }
        }
        if (!in.eof()) throw std::runtime_error("cannot read Ergo RHT256 basis");
        for (auto& l : layers) {
            for (const auto* t : {l.up_exps,l.down_exps}) {
                if (!t || !t->rht256) continue;
                if (t->basis_signs.empty()) throw std::runtime_error(t->info->name+": missing RHT256 sign record");
                l.fixed_bytes += t->basis_signs.size();
            }
        }
    } else if (!basis_path.empty()) {
        throw std::runtime_error("--rht-basis is only for a Magnitude RHT256 model");
    }
}

const Tensor& Pack::require(std::string_view name, std::initializer_list<uint64_t> shape, bool vector) const {
    auto it = tensors.find(name);
    if (it == tensors.end()) throw std::runtime_error("missing Ergo tensor " + std::string(name));
    const auto& t = it->second;
    if (!std::ranges::equal(t.info->shape, shape))
        throw std::runtime_error(std::string(name) + ": unexpected Ergo tensor shape");
    if (vector ? t.type() != 0 : !matrix_type(t.type()))
        throw std::runtime_error(std::string(name) + ": unsupported Ergo tensor type " + t.info->type_name());
    return t;
}

uint64_t Pack::layer_kv_bytes(size_t layer, int context) const {
    return uint64_t(layers.at(layer).swa ? kv_ring_rows(context, window) : context) * uint64_t(kv_heads)
        * uint64_t(head_dim) * 2 * 2;
}

uint64_t Pack::max_expert_bytes() const {
    uint64_t n = 0;
    for (const auto& l : layers) n = std::max(n, l.expert_bytes);
    return n;
}
} // namespace ergo
