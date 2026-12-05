#pragma once

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string_view>

namespace ergo {

enum class PrefillAttention { reference, batched };
constexpr int prefill_attention_head_dim = 128;
constexpr int prefill_attention_group = 4;

inline PrefillAttention parse_prefill_attention(std::string_view s) {
    if (s == "reference") return PrefillAttention::reference;
    if (s == "batched") return PrefillAttention::batched;
    throw std::runtime_error("--prefill-attention expects reference or batched");
}

inline const char* prefill_attention_name(PrefillAttention mode) {
    return mode==PrefillAttention::batched ? "batched" : "reference";
}

inline size_t prefill_attention_scores(int batch,int heads,int keys) {
    return size_t(std::min(batch,prefill_attention_group))*heads*keys;
}

} // namespace ergo
