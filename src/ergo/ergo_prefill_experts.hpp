#pragma once

#include "ergo_pack.hpp"

#include <algorithm>
#include <stdexcept>

namespace ergo {

enum class PrefillExperts { reference, grouped };
inline constexpr int prefill_expert_tile = 16;
inline constexpr int iq2_s_type = 22, iq2_xxs_type = 16;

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
           (up.type()==iq2_xxs_type && down.type()==iq2_xxs_type && up.rht256 && down.rht256);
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
