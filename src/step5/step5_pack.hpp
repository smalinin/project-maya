#pragma once

#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace maya { class GgufFile; }

namespace step5 {

struct Tensor {
    const uint8_t* data;
    uint64_t row_bytes, bytes, offset;
    int type, file;
    std::vector<uint64_t> shape;
};
struct Layer {
    int heads, kv_heads, rope, ff;
    bool sliding, moe;
    float theta, expert_clamp, shared_clamp;
    std::map<std::string, const Tensor*> weights;
    const Tensor* get(const std::string& name) const {
        auto it = weights.find(name);
        return it == weights.end() ? nullptr : it->second;
    }
};

class Pack {
public:
    // Only maps source files and reads metadata. Device allocations belong to the runtime.
    explicit Pack(const std::filesystem::path& first, const std::filesystem::path& drafter = {});
    ~Pack();
    Pack(const Pack&) = delete;
    Pack& operator=(const Pack&) = delete;
    const Tensor& get(const std::string& key) const;
    const Tensor* find(const std::string& key) const;
    uint64_t identity() const;
    int embd, vocab, trunk, mtp, experts, used, window, key_dim, value_dim, context, shared;
    int bos, eos;
    bool normalize_experts, has_mtp;
    float eps, expert_scale;
    std::vector<std::filesystem::path> paths;
    std::map<std::string, Tensor> tensors;
    std::vector<Layer> layers;
private:
    std::vector<std::unique_ptr<maya::GgufFile>> shards;
};

struct DeviceRoom { uint64_t free; double rate = 1; };
struct LayerCost { uint64_t fixed, expert; int count; };
struct Placement { int device, residents; };
std::vector<Placement> place(const std::vector<LayerCost>& layers,
                             const std::vector<DeviceRoom>& devices,
                             const std::vector<int>& layer_starts = {});
uint64_t cache_bytes(const Pack&, const Layer&, int context, int chunk, bool q8, bool csa);

} // namespace step5
