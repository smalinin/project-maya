#pragma once

#include "ergo_pack.hpp"

#include <algorithm>
#include <stdexcept>

namespace ergo {

enum class PrefillMxfp8 { reference, grouped };

inline PrefillMxfp8 parse_prefill_mxfp8(std::string_view s) {
    if (s=="reference") return PrefillMxfp8::reference;
    if (s=="grouped") return PrefillMxfp8::grouped;
    throw std::runtime_error("--prefill-mxfp8 needs reference or grouped");
}

inline const char* prefill_mxfp8_name(PrefillMxfp8 mode) {
    return mode==PrefillMxfp8::grouped ? "grouped" : "reference";
}

inline bool grouped_mxfp8_supported(const Layer& l) {
    const auto fp8 = [](const Tensor* t) { return t && t->scales; };
    return ((fp8(l.qkv)) || (fp8(l.q) && fp8(l.k) && fp8(l.v))) &&
           fp8(l.attn_out) && fp8(l.up) && fp8(l.down);
}

inline uint64_t prefill_mxfp8_workspace(const Pack& p, int batch, int ffn_width) {
    return sizeof(float)*uint64_t(batch)*(2*uint64_t(p.heads+p.kv_heads)*p.head_dim+ffn_width);
}

} // namespace ergo
