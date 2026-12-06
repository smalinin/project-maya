#pragma once

#include "ergo_draft.hpp"
#include "ergo_prefill_attention.hpp"
#include "ergo_profile.hpp"
#include "ergo_prefill_experts.hpp"
#include "ergo_prefill_mxfp8.hpp"

#include <iosfwd>
#include <span>

namespace ergo {

struct ExpertStats {
    uint64_t hit{}, staged{}, bytes{}, uploads{}, cache_hits{}, pp_cache_hits{};
    uint64_t pp_mxfp8_batches{}, pp_group_calls{}, pp_group_rows{};
};

class Model {
public:
    Model(const Pack&, int context, uint64_t reserve, const std::vector<int>& split,
          const DraftPack* draft = nullptr, int batch = 1, ExpertProfile* profile = nullptr,
          int cache_slots = 0, int prefill_cache_slots = 0,
          PrefillAttention attention = PrefillAttention::reference, bool provision_pipeline = false,
          PrefillExperts experts = PrefillExperts::reference, PrefillMxfp8 mxfp8 = PrefillMxfp8::reference,
          bool profile_residency = false);
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    void step(int token, int position, std::span<float> logits = {}, std::ostream* trace = nullptr);
    // Evaluate a contiguous provisional block. An output span may hold only the final
    // row (prefill), all rows (verification), or no rows. Commit one prefix before reuse.
    void eval_batch(std::span<const int> tokens, int position, std::span<float> logits,
                    bool all_logits, std::ostream* trace = nullptr);
    void commit_batch(int prefix);
    bool has_prefill_pipeline() const;
    // Prefill exactly two full batches, committing KV in layer order on each GPU.
    void prefill_pair(std::span<const int> tokens, int position, std::span<float> logits);
    void set_expert_phase(bool decode);
    void set_prefill_attention(PrefillAttention mode);
    void set_prefill_experts(PrefillExperts mode);
    void set_prefill_mxfp8(PrefillMxfp8 mode);
    std::vector<Proposal> propose(int anchor, int pos, int count, float min_confidence);
    const Placement& placement() const;
    ExpertStats stats() const;
    void memory_report(std::ostream&) const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

std::vector<uint64_t> cuda_budgets();

} // namespace ergo
