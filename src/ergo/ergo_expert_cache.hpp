#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ergo {

constexpr int max_expert_cache_slots = 128;

inline int fit_expert_cache(uint64_t room, uint64_t routed, uint64_t stride, int wanted) {
    // This cache borrows slots from the static budget, and has nothing to do
    // on a GPU that can already keep all its expert weights resident.
    if (!wanted || !stride || routed <= room) return 0;
    return static_cast<int>(std::min<uint64_t>(wanted,room/stride));
}

// Small, per-device LRU metadata. Keys are local (layer, expert) indices.
// A caller reserves a slot before overwriting it and publishes only after
// enqueueing both uploads. Cache data consumers share that CUDA stream.
class ExpertCache {
public:
    static constexpr size_t miss = size_t(-1);

    ExpertCache(size_t capacity, size_t key_count) : slots_(capacity), index_(key_count,miss) {}

    size_t find(size_t key) {
        const auto i = index_[key];
        if (i != miss) slots_[i].used = ++clock_;
        return i;
    }

    size_t reserve() {
        const auto at = std::min_element(slots_.begin(),slots_.end(),[](const Slot& a,const Slot& b) {
            return a.used < b.used;
        });
        if (at == slots_.end()) return miss;
        if (at->key != miss) index_[at->key] = miss;
        *at = {};
        return size_t(at-slots_.begin());
    }

    void publish(size_t slot, size_t key) {
        slots_[slot] = {key,++clock_};
        index_[key] = slot;
    }

private:
    struct Slot { size_t key{miss}; uint64_t used{}; };
    std::vector<Slot> slots_;
    std::vector<size_t> index_;
    uint64_t clock_{};
};

} // namespace ergo
