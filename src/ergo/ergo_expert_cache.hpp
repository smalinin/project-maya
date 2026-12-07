#pragma once

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ergo {

constexpr int max_expert_cache_slots = 128;

inline int prefill_cache_share(int fitted, int requested) {
    return std::min(fitted,requested);
}

inline int fit_expert_cache(uint64_t room, uint64_t routed, uint64_t stride, int wanted) {
    // This cache borrows slots from the static budget, and has nothing to do
    // on a GPU that can already keep all its expert weights resident.
    if (!wanted || !stride || routed <= room) return 0;
    return static_cast<int>(std::min<uint64_t>(wanted,room/stride));
}

// Small, per-device LRU metadata. Keys are local (layer, expert) indices.
// A caller reserves a slot before overwriting it and publishes only after
// enqueueing both uploads. Consumers must wait for these uploads before reading the slots.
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

// Prefill visits hundreds of distinct cold experts per GPU batch, so an LRU
// churns through its slots before the next visit. Pick a protected set from
// the four completed batches instead. Other experts use the old staging area.
class PrefillExpertCache {
public:
    static constexpr size_t miss = size_t(-1);

    PrefillExpertCache(size_t capacity, size_t key_count)
        : keys_(capacity,miss), index_(key_count,miss), first_(key_count,miss),
          history_(key_count), wanted_(key_count) {
        ranked_.reserve(key_count);
    }

    void begin_batch() {
        ranked_.clear();
        std::fill(wanted_.begin(),wanted_.end(),0);
        for (size_t key = 0; key < history_.size(); ++key) {
            history_[key] &= past_mask; // a failed batch may have left observations pending
            if (history_[key]) ranked_.push_back(key);
        }
        const auto count = std::min(keys_.size(),ranked_.size());
        std::partial_sort(ranked_.begin(),ranked_.begin()+count,ranked_.end(),[&](size_t a,size_t b) {
            const int an = std::popcount(history_[a]), bn = std::popcount(history_[b]);
            if (an != bn) return an > bn;
            if ((index_[a] == miss) != (index_[b] == miss)) return index_[a] != miss;
            return first_[a] < first_[b];
        });
        for (size_t i = 0; i < count; ++i) wanted_[ranked_[i]] = 1;
        for (auto& key : keys_) {
            if (key == miss || wanted_[key]) continue;
            index_[key] = miss;
            key = miss;
        }
    }

    void observe(size_t key) {
        if (first_[key] == miss) first_[key] = clock_++;
        history_[key] |= pending;
    }

    void end_batch() {
        for (auto& marks : history_)
            marks = uint8_t(((marks << 1) & past_mask) | bool(marks & pending));
    }

    size_t find(size_t key) const { return index_[key]; }

    size_t reserve(size_t key) const {
        if (!wanted_[key]) return miss;
        const auto slot = std::find(keys_.begin(),keys_.end(),miss);
        return slot == keys_.end() ? miss : size_t(slot-keys_.begin());
    }

    void publish(size_t slot,size_t key) {
        keys_[slot] = key;
        index_[key] = slot;
    }

private:
    static constexpr uint8_t pending = 0x10, past_mask = 0x0f;
    std::vector<size_t> keys_, index_, first_, ranked_;
    std::vector<uint8_t> history_, wanted_;
    size_t clock_{};
};

} // namespace ergo
