#pragma once

#include "ergo_pack.hpp"

namespace ergo {

inline constexpr int max_draft_block = 16;

struct DraftLayer {
    const Tensor *attn_norm{}, *q{}, *k{}, *v{}, *q_norm{}, *k_norm{}, *out{};
    const Tensor *ffn_norm{}, *gate{}, *up{}, *down{};
};

// Ergo uses the base DFlash backbone with a DSpark Markov and optional confidence
// head, not the DFlash2 selector or the DSpark recurrent head used by other models.
struct DraftPack {
    DraftPack(const Pack& target, const std::filesystem::path& path);
    DraftPack(const DraftPack&) = delete;
    DraftPack& operator=(const DraftPack&) = delete;

    const std::filesystem::path path;
    maya::GgufFile file;
    int embd{}, heads{}, kv_heads{}, head_dim{}, ff{}, vocab{}, rank{};
    int block{}, window{}, mask_token{};
    float epsilon{}, rope_base{};
    bool sample_from_anchor{};
    std::vector<int> taps;
    std::map<std::string, Tensor, std::less<>> tensors;
    const Tensor *fc{}, *enc_norm{}, *out_norm{}, *markov_row{}, *markov_head{}, *markov_bias{}, *confidence{}, *confidence_bias{};
    std::vector<DraftLayer> layers;

    int max_draft() const { return block - int(!sample_from_anchor); }
    int capacity(int context) const { return std::min(context, window); }
    uint64_t weights_bytes{};
    uint64_t kv_bytes(int context) const;
    uint64_t reserve_bytes(int context) const;
};

std::vector<uint64_t> budgets_for_draft(std::vector<uint64_t> budgets, const DraftPack* draft, int context);

struct Proposal {
    int token;
    float confidence;
};

} // namespace ergo
