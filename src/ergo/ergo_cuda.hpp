#pragma once

#include "ergo_draft.hpp"
#include "ergo_prefill_attention.hpp"
#include "ergo_profile.hpp"
#include "ergo_prefill_experts.hpp"
#include "ergo_prefill_mxfp8.hpp"

#include <array>
#include <iosfwd>
#include <span>
#include <vector>

namespace ergo {

enum class TgPhase { edge, qkv, attention_kv, attention_out, dense_ffn, routing, experts, h2d, lm_head, count };
inline constexpr std::array tg_phase_names{
    "edge", "qkv", "attention_kv", "attention_out", "dense_ffn", "routing", "experts", "h2d", "lm_head"
};
static_assert(tg_phase_names.size()==size_t(TgPhase::count));

struct ExpertStats {
    uint64_t hit{}, staged{}, bytes{}, uploads{}, cache_hits{}, pp_cache_hits{};
    uint64_t pp_mxfp8_batches{}, pp_quant_batches{}, pp_device_routes{}, pp_swa_batches{}, pp_tiled_batches{}, pp_group_calls{}, pp_group_rows{};
    uint64_t pp_route_checked{}, pp_route_id_diffs{}, pp_route_gain_diffs{};
    uint64_t stage_host_ns{}, decode_device_ns{}, decode_up_reused{}, gpu_routed_layers{};
    uint64_t tg_samples{}, tg_kv_split{}, tg_kv_tiled{}, tg_graph_layers{}, tg_shared_ffn_layers{}, tg_load_overlap_layers{};
    std::array<double,tg_phase_names.size()> tg_sample_ms{};
};

class Model {
public:
    Model(const Pack&, int context, uint64_t reserve, const std::vector<int>& split,
          const DraftPack* draft = nullptr, int batch = 1, ExpertProfile* profile = nullptr,
          int cache_slots = 0, int prefill_cache_slots = 0,
          PrefillAttention attention = PrefillAttention::reference, bool provision_pipeline = false,
          PrefillExperts experts = PrefillExperts::reference, PrefillMxfp8 mxfp8 = PrefillMxfp8::reference,
          bool profile_residency = false, bool record_split = false, bool batch_draft_verification = false);
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    void restore_logits(int last_position, std::span<float> logits);
    void step(int token, int position, std::span<float> logits = {}, std::ostream* trace = nullptr);
    // Evaluate a contiguous provisional block. An output span may hold only the final
    // row (prefill), all rows (verification), or no rows. Commit one prefix before reuse.
    void eval_batch(std::span<const int> tokens, int position, std::span<float> logits,
                    bool all_logits, std::ostream* trace = nullptr);
    void commit_batch(int prefix);
    bool has_prefill_pipeline() const;
    // Prefill a wave of two to eight full batches, committing KV in layer order on each GPU.
    void prefill_wave(std::span<const int> tokens, int position, std::span<float> logits);
    void set_expert_phase(bool decode);
    void set_prefill_attention(PrefillAttention mode);
    void set_prefill_experts(PrefillExperts mode);
    void set_prefill_mxfp8(PrefillMxfp8 mode);
    void set_decode_expert_up_reuse(bool enable);
    std::vector<Proposal> propose(int anchor, int pos, int count, float min_confidence);
    const Placement& placement() const;
    ExpertStats stats() const;
    std::vector<ExpertStats> stats_by_device() const;
    void write_tg_split(std::ostream&) const;
    void memory_report(std::ostream&) const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

std::vector<uint64_t> cuda_budgets();
std::vector<std::string> tg_split_device_keys();

} // namespace ergo
