// A Hy4 DFly2 GGUF selected at launch, independent of the trunk pack's tensor index.
#pragma once

#include "maya/artifact/gguf_reader.hpp"

#include <filesystem>
#include <limits>
#include <type_traits>

namespace maya::hy4_drafter {

inline constexpr const char* prefix = "model.dfly_layers.";

// Calibration belongs to the selected weights, including a replacement at the same path.
inline std::string identity(const std::string& path) {
    if (path.empty()) return {};
    std::error_code ec;
    auto file = std::filesystem::weakly_canonical(path, ec);
    const std::string name = ec ? path : file.string();
    ec.clear();
    const auto size = std::filesystem::file_size(path, ec);
    const std::string bytes = ec ? "missing" : std::to_string(size);
    ec.clear();
    const auto time = std::filesystem::last_write_time(path, ec);
    return "|drafter " + name + " " + bytes + " " +
           (ec ? "missing" : std::to_string(time.time_since_epoch().count()));
}

// Called after reading hy4.txt/tensors.txt, before mapping any of the pack's files. Replace only
// DFly2's tensors and geometry. Compact the file table so an absent legacy drafter is never opened.
template <class Pack>
bool replace(Pack& p, const std::string& path, std::string& error) {
    if (path.empty()) return true;  // old profiles continue to use their pack
    try {
        GgufFile file(path);
        auto text = [&](const std::string& key, const std::string& fallback = "") {
            const auto* v = file.get(key);
            if (!v) return fallback;
            if (v->type != MetaType::STRING) throw std::runtime_error(key + " must be a string");
            return v->s;
        };
        auto integer = [](const MetaValue& v, const std::string& key) -> int64_t {
            switch (v.type) {
            case MetaType::U8: case MetaType::I8: case MetaType::U16: case MetaType::I16:
            case MetaType::U32: case MetaType::I32: case MetaType::U64: case MetaType::I64:
            case MetaType::BOOL: return (int64_t) v.u;
            default: throw std::runtime_error(key + " must be an integer");
            }
        };
        auto number = [&](const std::string& key, int64_t fallback) {
            const auto* v = file.get(key);
            return v ? integer(*v, key) : fallback;
        };
        auto array = [&](const std::string& key) {
            std::vector<int64_t> out;
            const auto* v = file.get(key);
            if (!v) return out;
            if (v->type != MetaType::ARRAY || v->items.size() != v->count)
                throw std::runtime_error(key + " must be an integer array of at most 64 items");
            for (const auto& item : v->items) out.push_back(integer(item, key));
            return out;
        };
        const bool full = p.str("arch") == "hy_v4";
        const std::string arch = full ? "hy_v4_dfly2" : "hy_v4_flash_dfly";
        const std::string key = arch + ".";
        if (text("general.architecture") != arch ||
            (full ? text(key + "target_architecture") != "hy_v4" : text("general.type") != "drafter"))
            throw std::runtime_error("expected a " + arch + " drafter for " + p.str("arch"));
        if (number("split.count", 1) != 1)
            throw std::runtime_error("the drafter must be a single GGUF file");
        const int64_t E = (int64_t) p.num("n_embd"), Q = (int64_t) p.num("q_lora");
        const int64_t K = (int64_t) p.num("kv_lora"), rope = (int64_t) p.num("rope_dim");
        const int64_t km = (int64_t) p.num("k_mla"), vm = (int64_t) p.num("v_mla");
        const auto heads_by_layer = p.ints("heads"), swa = p.ints("swa"), indexer = p.ints("indexer");
        const int64_t n = number(key + "block_count", 0);
        const int64_t heads = number(key + "attention.head_count", full && !heads_by_layer.empty() ? heads_by_layer[0] : 0);
        const int64_t tokens = full ? number(key + "block_size", 0) - 1 : number(key + "num_speculative_tokens", 5);
        const int64_t mask = number(key + "mask_token_id", -1);
        const auto targets = array(key + "target_kv_layers");
        const auto indices = file.get(key + "target_index_layers") ? array(key + "target_index_layers") : targets;
        if (n < 1 || n > 64 || targets.size() != (size_t) n || targets != indices ||
            std::set<int64_t>(targets.begin(), targets.end()).size() != targets.size() ||
            heads < 1 || heads_by_layer.empty() || heads > *std::max_element(heads_by_layer.begin(), heads_by_layer.end()) ||
            tokens < 1 || tokens > 15 || mask < 0 || mask >= (int64_t) p.num("n_vocab"))
            throw std::runtime_error("incompatible draft layers, heads, block size or mask token");
        if (full && number(key + "target_index_top_k", 0) != (int64_t) p.num("ix_top_k"))
            throw std::runtime_error("target indexer top-k does not match the model");
        for (const auto& item : std::vector<std::pair<std::string, int64_t>>{
                 {"embedding_length", E}, {"attention.q_lora_rank", Q}, {"attention.kv_lora_rank", K}})
            if (number(key + item.first, item.second) != item.second)
                throw std::runtime_error(item.first + " does not match the model");
        const std::string fusion = text(key + "mtp_fusion", "slot0");
        const bool lc = number(key + "logit_correction", 0) != 0;
        const bool hc = number(key + "hidden_correction", !lc) != 0;
        if ((fusion != "slot0" && fusion != "fuse012") || lc == hc || (full && (lc || fusion != "slot0")))
            throw std::runtime_error("incompatible DFly2 fusion or correction mode");
        for (int64_t target : targets)
            if (target < 0 || target >= (int64_t) p.num("n_layer") || (size_t) target >= swa.size() ||
                (size_t) target >= indexer.size() || swa[(size_t) target] || !indexer[(size_t) target])
                throw std::runtime_error("target layer " + std::to_string(target) + " is not an indexed model layer");

        using Tensor = typename std::decay_t<decltype(p.t)>::mapped_type;
        std::map<std::string, Tensor> tensors;
        const int added = (int) p.files.size();
        for (const auto& source : file.tensors()) {
            if (source.name.rfind(prefix, 0) != 0)
                throw std::runtime_error(source.name + " is not a DFly2 tensor");
            int block = 0, bytes = 0;
            std::string type = ggml_type_name(source.type);
            if (source.type == 19) type = "IQ1_S", block = 256, bytes = 50;
            else if (source.type == 29) type = "IQ1_M", block = 256, bytes = 56;
            else if (source.type == 43) type = "F8_E4M3", block = 1, bytes = 1;
            else if (!block_geometry(source.type, block, bytes))
                throw std::runtime_error(source.name + ": unsupported GGUF tensor type " + std::to_string(source.type));
            if (source.shape.empty() || !source.shape[0] || source.shape[0] % block)
                throw std::runtime_error(source.name + ": incomplete quantization blocks");
            uint64_t count = source.shape[0] / block;
            for (size_t i = 1; i < source.shape.size(); ++i) {
                if (!source.shape[i] || count > UINT64_MAX / source.shape[i])
                    throw std::runtime_error(source.name + ": invalid dimensions");
                count *= source.shape[i];
            }
            if (count > UINT64_MAX / (unsigned) bytes)
                throw std::runtime_error(source.name + ": tensor size overflows");
            const uint64_t size = count * bytes;
            if (file.data_start() > file.file_size() || source.offset > file.file_size() - file.data_start() ||
                size > file.file_size() - file.data_start() - source.offset)
                throw std::runtime_error(source.name + ": tensor extends past the end of the GGUF");
            Tensor t;
            t.name = source.name; t.type = type; t.file = added;
            t.off = file.data_start() + source.offset; t.bytes = size;
            for (auto dim : source.shape) {
                if (dim > INT64_MAX) throw std::runtime_error(source.name + ": dimension overflows");
                t.ne.push_back((int64_t) dim);
            }
            tensors.emplace(t.name, std::move(t));
        }
        auto shape = [&](const std::string& name, std::vector<int64_t> want) {
            auto it = tensors.find(name);
            if (it == tensors.end() || it->second.ne != want)
                throw std::runtime_error(name + ": missing tensor or incompatible shape");
        };
        int64_t ff = 0;
        for (int64_t i = 0; i < n; ++i) {
            const std::string layer = std::string(prefix) + std::to_string(i) + ".", attn = layer + "self_attn.";
            shape(attn + "q_a_proj.weight", {E, Q});
            shape(attn + "q_b_proj.weight", {Q, heads * km});
            shape(attn + "kv_a_proj_with_mqa.weight", {E, K + rope});
            shape(attn + "kv_b_proj.weight", {K, heads * (km - rope + vm)});
            shape(attn + "linear_gate.weight", {E, heads * vm});
            shape(attn + "o_proj.weight", {heads * vm, E});
            shape(attn + "learnable_sink_param", {heads});
            const auto up = tensors.find(layer + "mlp.up_proj.weight");
            if (up == tensors.end() || up->second.ne.size() != 2 || up->second.n(0) != E ||
                up->second.n(1) < 256 || up->second.n(1) % 256 || (ff && ff != up->second.n(1)))
                throw std::runtime_error(layer + "mlp.up_proj.weight: incompatible feed-forward shape");
            ff = up->second.n(1);
            shape(layer + "mlp.gate_proj.weight", {E, ff});
            shape(layer + "mlp.down_proj.weight", {ff, E});
        }
        const std::string top = prefix;
        shape(top + "mtp_fusion.eh_proj.weight", {2 * E, E});
        shape(top + "mtp_fusion.gate", {E});
        shape(top + "final_norm.weight", {E});
        std::map<std::string, std::string> flags;
        if (fusion == "fuse012") {
            shape(top + "mtp_fusion.gate1", {E});
            shape(top + "mtp_fusion.gate2", {E});
            flags["dfly_fusion"] = fusion;
        }
        const int64_t vocab = (int64_t) p.num("n_vocab");
        int64_t rank = 0;
        if (hc) {
            const auto gate = tensors.find(top + "hidden_correction.gate_proj.weight");
            if (gate == tensors.end() || gate->second.ne.size() != 2 || gate->second.n(0) != 2 * E ||
                gate->second.n(1) < 32 || gate->second.n(1) % 32)
                throw std::runtime_error("incompatible hidden correction shape");
            shape(top + "hidden_correction.up_proj.weight", gate->second.ne);
            shape(top + "hidden_correction.down_proj.weight", {gate->second.n(1), E});
        } else {
            const auto corr = top + "logit_correction.";
            shape(corr + "hidden_norm.weight", {E});
            shape(corr + "embed_norm.weight", {E});
            shape(corr + "gate_proj.weight", {2 * E, E});
            shape(corr + "up_proj.weight", {2 * E, E});
            const auto down = tensors.find(corr + "down_proj.weight");
            if (down == tensors.end() || down->second.ne.size() != 2 ||
                (rank = down->second.n(1)) < 32 || rank % 32)
                throw std::runtime_error("incompatible logit correction rank");
            shape(corr + "down_proj.weight", {E, rank});
            shape(corr + "out_proj.weight", {rank, vocab});
            flags["dfly_lc"] = "1";
            flags["dfly_lc_rank"] = std::to_string(rank);
            const auto scale = tensors.find(corr + "slot_scale");
            if (scale != tensors.end()) {
                if (scale->second.ne.size() != 1 || scale->second.n(0) < tokens)
                    throw std::runtime_error("too few DFly2 logit correction slots");
                flags["dfly_lc_slots"] = std::to_string(scale->second.n(0));
            }
        }
        if (number(key + "sample_from_anchor", 0)) flags["dfly_sample_from_anchor"] = "1";
        if (number(key + "has_own_lm_head", 0)) {
            shape(top + "lm_head.weight", {E, vocab});
            flags["dfly_own_lm_head"] = "1";
        }
        if (number(key + "confidence_head", 0)) {
            const bool with_lc = number(key + "confidence_head_with_lc", 0) != 0;
            shape(top + "confidence_head.proj.weight", {E + (with_lc ? rank : 0), 1});
            shape(top + "confidence_head.proj.bias", {1});
            flags["dfly_conf_head"] = "1";
            if (with_lc) flags["dfly_conf_with_lc"] = "1";
        }

        auto all = p.t;
        for (auto it = all.begin(); it != all.end();)
            if (it->first.rfind(prefix, 0) == 0) it = all.erase(it); else ++it;
        all.insert(tensors.begin(), tensors.end());
        auto files = p.files;
        files.push_back(std::filesystem::absolute(path).lexically_normal().string());
        std::vector<int> remap(files.size(), -1);
        for (const auto& item : all) {
            if (item.second.file < 0 || (size_t) item.second.file >= files.size())
                throw std::runtime_error(item.first + ": invalid pack file index");
            remap[(size_t) item.second.file] = 0;
        }
        std::vector<std::string> used;
        for (size_t i = 0; i < files.size(); ++i)
            if (remap[i] == 0) { remap[i] = (int) used.size(); used.push_back(files[i]); }
        for (auto& item : all) item.second.file = remap[(size_t) item.second.file];
        p.t.swap(all); p.files.swap(used);
        std::string target_list;
        for (int64_t target : targets) target_list += (target_list.empty() ? "" : ",") + std::to_string(target);
        // A replacement may switch back to a slot0 drafter with hidden correction.
        for (const char* name : {"dfly_fusion", "dfly_lc", "dfly_lc_rank", "dfly_lc_slots",
                                 "dfly_sample_from_anchor", "dfly_own_lm_head", "dfly_conf_head", "dfly_conf_with_lc"})
            p.kv.erase(name);
        p.kv.insert(flags.begin(), flags.end());
        p.kv["dfly_layers"] = std::to_string(n); p.kv["dfly_heads"] = std::to_string(heads);
        p.kv["dfly_ff"] = std::to_string(ff); p.kv["dfly_targets"] = target_list;
        p.kv["dfly_mask"] = std::to_string(mask); p.kv["dfly_tokens"] = std::to_string(tokens);
        return true;
    } catch (const std::exception& e) {
        error = "--drafter " + path + ": " + e.what();
        return false;
    }
}

}  // namespace maya::hy4_drafter
