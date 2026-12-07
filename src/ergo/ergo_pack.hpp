#pragma once

#include <maya/artifact/gguf_reader.hpp>

#include <algorithm>
#include <filesystem>
#include <limits>
#include <memory>
#include <string_view>

namespace ergo {

constexpr uint64_t MiB = 1ull << 20;
constexpr uint64_t GiB = 1ull << 30;
constexpr int max_prefill_batch = 512;
constexpr int max_tail_rewind = 128;

// Extra physical rows retain the old window while later tokens are being generated.
inline int kv_ring_rows(int context, int window) {
    const int visible = std::min(context, window);
    return visible + std::min(context-visible, max_tail_rewind);
}
inline int tail_state_rows(int context) { return std::min(context, max_tail_rewind+1); }
// Private to this GGUF dialect: other GGUF implementations assign type 43 differently.
constexpr int magnitude_fp8_type = 43;
constexpr int magnitude_scale_type = 24;
constexpr int magnitude_scale_block = 32;

struct Tensor {
    const maya::TensorInfo* info = nullptr;
    const maya::GgufFile* file = nullptr;
    size_t shard = 0;
    uint64_t row_bytes = 0;
    uint64_t bytes = 0;
    const Tensor* scales = nullptr;
    bool rht256 = false;
    std::vector<uint8_t> basis_signs{};

    uint64_t stored_bytes() const { return bytes + (scales ? scales->bytes : 0); }

    const uint8_t* data() const { return file->tensor_data(*info); }
    int type() const { return static_cast<int>(info->type); }
    uint64_t expert_bytes() const { return bytes / info->shape.at(2); }
    const uint8_t* expert(int i) const { return data() + expert_bytes() * uint64_t(i); }
};

struct Layer {
    const Tensor *attn_norm{}, *attn_post{}, *attn_resid{}, *qkv{}, *q{}, *k{}, *v{}, *attn_out{};
    const Tensor *q_norm{}, *k_norm{}, *ffn_norm{}, *ffn_post{}, *ffn_resid{};
    const Tensor *up{}, *down{}, *router{}, *bias{}, *exp_norm{}, *up_exps{}, *down_exps{}, *shared_norm{};
    int experts{}; // actual router width, zero on a dense layer
    bool swa{}, raw_attn_gate{}, raw_ffn_gate{};
    uint64_t fixed_bytes{}, expert_bytes{};
};

struct Pack {
    explicit Pack(const std::filesystem::path& first, const std::filesystem::path& basis_path = {});
    Pack(const Pack&) = delete;
    Pack& operator=(const Pack&) = delete;
    int max_context{}, embd{}, heads{}, kv_heads{}, head_dim{}, rope_dim{}, vocab{}, window{};
    int experts{}, top_k{}, dense_lead{}, dense_ff{}, expert_ff{}, shared_ff{}; // experts is the scratch stride
    size_t routed_experts{};
    float epsilon{}, rope_base{}, expert_scale{};
    bool expert_normalize{}, uses_mxfp8{}, uses_rht256{};
    uint64_t rht_seed{};
    uint64_t bytes{}, routed_bytes{};
    std::vector<std::filesystem::path> paths;
    std::vector<std::unique_ptr<maya::GgufFile>> shards;
    std::map<std::string, Tensor, std::less<>> tensors;
    const Tensor *embedding{}, *output_norm{}, *output{};
    std::vector<Layer> layers;

    const Tensor& require(std::string_view name, std::initializer_list<uint64_t> shape, bool vector = false) const;
    uint64_t layer_kv_bytes(size_t layer, int context) const;
    uint64_t max_expert_bytes() const;
};

struct DevicePlan {
    size_t begin{}, end{};
    uint64_t fixed{}, kv{}, staging{}, batch{}, resident{}, budget{}, expert_cache{}, shared_ffn{};
    bool prefill_router{};
    int cache_slots{}, prefill_expert_rows{}, prefill_mxfp8_ffn{}, prefill_quant_ffn{};
};

struct Placement {
    std::vector<DevicePlan> devices;
    std::vector<int> owner;
    std::vector<int> residents;
    uint64_t cold{};
};

// Budgets are free memory before the per-device driver/workspace reserve.
// The optional fixed split contains one positive layer count per device.
Placement place(const Pack& pack, int context, const std::vector<uint64_t>& budgets,
                uint64_t reserve, const std::vector<int>& fixed = {}, int batch = 1, int cache_slots = 0,
                bool prefill_attention = false, bool grouped_experts = false, bool grouped_mxfp8 = false);

} // namespace ergo
