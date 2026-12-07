#pragma once

#include "ergo_pack.hpp"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>

namespace ergo {

enum class PrefillExperts { reference, grouped };
inline constexpr int prefill_expert_tile = 16;
inline constexpr int iq2_s_type = 22, iq2_xxs_type = 16, q2_k_type = 10;

inline PrefillExperts parse_prefill_experts(std::string_view s) {
    if (s=="reference") return PrefillExperts::reference;
    if (s=="grouped") return PrefillExperts::grouped;
    throw std::runtime_error("--prefill-experts needs reference or grouped");
}

inline const char* prefill_experts_name(PrefillExperts mode) {
    return mode==PrefillExperts::grouped ? "grouped" : "reference";
}

inline bool grouped_experts_supported(const Layer& layer) {
    if (!layer.up_exps || !layer.down_exps) return false;
    const auto& up=*layer.up_exps; const auto& down=*layer.down_exps;
    return (up.type()==iq2_s_type && down.type()==iq2_s_type && !up.rht256 && !down.rht256) ||
           (up.type()==iq2_xxs_type && (down.type()==iq2_xxs_type ||
            (down.type()==q2_k_type && !up.rht256 && !down.rht256)));
}

inline std::string_view prefill_gpu_router_mode() {
    const char* value=std::getenv("MAYA_ERGO_PREFILL_GPU_ROUTER");
    return value ? std::string_view(value) : std::string_view{};
}

inline bool prefill_gpu_router_requested() {
    const auto mode=prefill_gpu_router_mode();
    return mode=="1" || mode=="check";
}

inline bool prefill_gpu_layer(const Layer& layer,int top) {
    return grouped_experts_supported(layer) && layer.up_exps->type()==iq2_xxs_type &&
           layer.experts<=256 && top==8;
}

inline bool decode_gpu_layer(const Layer& layer,int top,int residents,int decode_slots) {
    // All selected addresses must survive until both batched projections finish.
    return prefill_gpu_layer(layer,top) && (residents==layer.experts ||
           ((layer.up_exps->rht256 || layer.down_exps->rht256) && decode_slots>=top));
}

inline bool decode_gpu_router_enabled() {
    const auto* value=std::getenv("MAYA_ERGO_GPU_ROUTER");
    return !value || std::string_view(value)!="0";
}

// One up/down pass over the routed rows, with expert-sorted quantized inputs.
inline uint64_t prefill_router_workspace(const Pack& p,int batch) {
    const uint64_t rows=uint64_t(batch)*p.top_k, width=std::max(p.embd,p.expert_ff);
    const uint64_t tiles=(rows+7)/8+p.experts;
    return rows*(width+4*(width/32+p.expert_ff)+2*sizeof(int))+
           sizeof(int)*(3*tiles+p.experts+1);
}

inline int prefill_expert_quant_width(const Pack& p) {
    return std::max(p.embd,p.expert_ff);
}

inline uint64_t prefill_expert_workspace(const Pack& p, int batch, int rows) {
    if (!rows) return 0;
    const uint64_t q = prefill_expert_quant_width(p);
    return sizeof(int)*uint64_t(batch)*p.top_k +
        rows*(q + sizeof(float)*(q/32+uint64_t(p.embd)+p.expert_ff)) +
        (p.uses_rht256 ? sizeof(float)*(uint64_t(batch)*p.embd+uint64_t(rows)*p.expert_ff) : 0);
}

} // namespace ergo
