#pragma once
#include "step5_pack.hpp"
#include "step5_misses.hpp"
#include <cstdint>
#include <memory>
#include <optional>

namespace step5 {
struct Options {
    int context = 32768, chunk = 128, threads = 0;
    int reserve_mib = 1024;
    bool q8 = false, drafting = false, dry_run = false, learn = true, grouped = true, pipeline = true, route_overlap = true;
    std::optional<bool> q8_swa, q8_csa;
    bool uses_q8(bool sliding) const { return (sliding ? q8_swa : q8_csa).value_or(q8); }
    bool adaptive = false, fused_csa = false, indexed = false, graphs = false, dense_attention = false;
    bool gpu_router = false, mtp_prefill = true;
    bool bf16_boundaries = false, serial_verify = false;
    MissMode misses = MissMode::automatic;
    int stage_cache_mib = 128, prefill_cache_mib = 0, prefill_depth = 2;
    bool prefill_repeat = false, csa_block_topk = false, csa_prefill_packed = false;
    bool stage_cache_default = true, prefill_overlap = false;
    std::vector<int> gpus, layer_starts;
    std::filesystem::path profile, batch_profile;
    int batch_profile_gpu = -1;
};
struct PrefillOptions {
    bool cache,trace,overlap,repeat,timing,csa_timing,block_topk,verify_topk;
    int depth,expert_sample;
    bool packed_queries,region_digest;
    bool reserve_workspace,reset_workspace,workspace_stats;
};
struct Counters {
    uint64_t gpu = 0, cpu = 0, bytes = 0, swaps = 0;
    uint64_t fused_batches = 0, indexed_calls = 0, graph_replays = 0;
    uint64_t csa_select_calls = 0, csa_packed_calls = 0, dense_attention_calls = 0;
    uint64_t mtp_prefill_rows = 0, mtp_prefill_pipeline = 0;
    uint64_t mtp_decode_kv_head_rows = 0;
    uint64_t gpu_routed = 0, miss_cpu_batches = 0, miss_gpu_batches = 0, miss_gpu_rows = 0, miss_bytes = 0;
    uint64_t stage_cache_hits = 0, stage_cache_fills = 0, stage_cache_saved = 0;
    uint64_t prefill_expert_reads = 0, prefill_expert_repeats = 0, prefill_expert_repeat_bytes = 0;
    uint64_t prefill_cache_hits = 0, prefill_cache_fills = 0, prefill_cache_saved = 0;
    uint64_t prefill_overlap_batches = 0, prefill_overlap_uploads = 0;
};
class Model {
public:
    Model(const Pack&, const Options&);
    ~Model();
    void forward(const int* tokens, int count, int start, const float* image_embeddings = nullptr, int prompt_end = 0);
    // Logits for the last forward row, or for a specific row of its batch.
    std::vector<float> logits(int row = -1);
    // Seed a draft from committed trunk hidden states and the corresponding shifted tokens.
    void draft_sync(const int* shifted_tokens, int count, int start);
    std::vector<int> draft(int token, int pos, int count);
    void commit_routes(int position);
    void save_profile() const;
    Counters counters() const;
    int cuda_device() const;
    int prefill_span() const;
    void request_paths(bool grouped, bool pipeline, bool drafting, bool learn, bool fused, bool indexed, bool graphs, bool gpu_router, MissMode misses, bool mtp_prefill);
    void memory_report() const;
    void begin_stage_cache(bool enabled);
    void begin_prefill(const PrefillOptions&);
    void prefill_timing_report();
    void prefill_expert_report() const;
private:
    struct Impl;
    std::unique_ptr<Impl> p;
};
} // namespace step5
