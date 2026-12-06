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

inline constexpr int prefill_projection_tile = 8;

inline bool grouped_quant_projections_supported(const Layer& layer) {
    const auto q8 = [](const Tensor* t) { return t && !t->scales && t->type()==8; };
    const auto ffn = [&](const Tensor* t) { return q8(t) || (t && !t->scales && t->type()==12); };
    return (q8(layer.qkv) || (q8(layer.q) && q8(layer.k) && q8(layer.v))) &&
           q8(layer.attn_out) && ffn(layer.up) && ffn(layer.down);
}

inline uint64_t prefill_quant_workspace(const Pack& p, int batch, int ffn_width) {
    const uint64_t width = std::max({p.embd,p.heads*p.head_dim,ffn_width});
    return batch*(width+sizeof(float)*(width/32));
}

inline uint64_t prefill_mxfp8_workspace(const Pack& p, int batch, int ffn_width) {
    return sizeof(float)*uint64_t(batch)*(2*uint64_t(p.heads+p.kv_heads)*p.head_dim+ffn_width);
}

} // namespace ergo
