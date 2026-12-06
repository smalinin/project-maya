#pragma once

#include "ergo_pack.hpp"
#include <functional>
#include <iosfwd>

namespace ergo {
class ExpertProfile;

struct TgSplitLayer {
    size_t gpu{};
    unsigned samples{};
    uint64_t h2d_bytes{};
    double qkv{}, kv{}, attention_out{}, dense{}, routing{}, experts{}, h2d{};
};

struct TgSplitTrace {
    int context{};
    size_t steps{};
    std::vector<TgSplitLayer> layers;
    std::vector<double> edge_ms;
    std::vector<std::string> device_keys; // ordered CUDA UUID and PCI bus ID (v2)
    std::vector<int> routes; // step, layer, selected rank; dense layer entries are -1

    void write(std::ostream&, const Pack&) const;
    static TgSplitTrace read(const std::filesystem::path&, const Pack&, int context, size_t devices);
};

// Inspect the existing plan and each feasible single-boundary move. A start
// may use the returned split after checking the calibration's device order.
std::vector<int> report_tg_splits(std::ostream&, const Pack&, const ExpertProfile*, const TgSplitTrace&,
                                 const Placement&, int prefill_cache_slots,
                                 const std::function<Placement(const std::vector<int>&)>&);
} // namespace ergo
