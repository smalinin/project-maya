#pragma once

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string_view>

namespace ergo {

enum class PrefillAttention { reference, global_batched, batched, tiled };
constexpr int prefill_attention_head_dim = 128;
constexpr int prefill_attention_group = 4;

inline PrefillAttention parse_prefill_attention(std::string_view s) {
    if (s == "reference") return PrefillAttention::reference;
    if (s == "batched") return PrefillAttention::batched;
    if (s == "global-batched") return PrefillAttention::global_batched;
    if (s == "tiled") return PrefillAttention::tiled;
    throw std::runtime_error("--prefill-attention expects reference, global-batched, batched or tiled");
}

inline const char* prefill_attention_name(PrefillAttention mode) {
    if (mode==PrefillAttention::global_batched) return "global-batched";
    if (mode==PrefillAttention::tiled) return "tiled";
    return mode==PrefillAttention::batched ? "batched" : "reference";
}

constexpr int prefill_swa_queries=16;
inline int prefill_attention_splits(int keys) { return std::clamp(keys/1024,1,16); }

inline size_t prefill_attention_scores(int batch,int heads,int keys,int window) {
    const size_t global=size_t(std::min(batch,prefill_attention_group))*keys;
    const size_t local=size_t(std::min(batch,prefill_swa_queries))*std::min(window,keys);
    return size_t(heads)*std::max(global,local);
}

} // namespace ergo
