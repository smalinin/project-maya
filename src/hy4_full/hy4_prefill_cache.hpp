#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

namespace hy4_full {

// A layer owns its slots across microbatches. A sequential scan over all the layers would otherwise
// evict a whole small cache before the next microbatch reached any of the same experts.
class PrefillMissCache {
public:
    struct Access { int slot = -1; bool hit = false; };
    struct Batch {
        std::vector<Access> access;
        int repeated = 0;
    };
    void reset(int layers, int experts, const std::vector<int>& partial, int slots) {
        state_.assign((size_t) layers, {});
        int first = 0;
        for (size_t i = 0; i < partial.size(); ++i) {
            auto& s = state_[(size_t) partial[i]];
            s.first = first;
            const int count = slots / (int) partial.size() + ((int) i < slots % (int) partial.size() ? 1 : 0);
            first += count;
            s.held.assign((size_t) count, -1);
            s.frequency.assign((size_t) experts, 0.0f);
            s.previous.assign((size_t) experts, false);
        }
    }
    // ids is the existing sorted list of this layer's misses. Preserve the kernel's grouping and sum order.
    Batch batch(int layer, const std::vector<int>& ids) {
        auto& s = state_[(size_t) layer];
        Batch result{std::vector<Access>(ids.size())};
        for (int id : ids) result.repeated += s.previous[(size_t) id];
        std::fill(s.previous.begin(), s.previous.end(), false);
        for (int id : ids) s.previous[(size_t) id] = true;
        if (s.held.empty()) return result;
        for (float& n : s.frequency) n *= 0.8f;
        for (int id : ids) s.frequency[(size_t) id] += 1.0f;
        const auto higher = [&](int a, int b) {
            return s.frequency[(size_t) a] != s.frequency[(size_t) b]
                ? s.frequency[(size_t) a] > s.frequency[(size_t) b] : a < b;
        };
        // All hits read the old slot first. A slot whose old weight is needed later in this batch is
        // protected until the next batch; this lets the caller overlap both copies and computation.
        for (size_t i = 0; i < ids.size(); ++i) {
            const auto found = std::find(s.held.begin(), s.held.end(), ids[i]);
            if (found != s.held.end()) result.access[i] = {s.first + (int) (found - s.held.begin()), true};
        }
        std::vector<size_t> candidates;
        for (size_t i = 0; i < ids.size(); ++i)
            if (!result.access[i].hit && s.frequency[(size_t) ids[i]] > 1.0f) candidates.push_back(i);
        std::sort(candidates.begin(), candidates.end(), [&](size_t i, size_t j) { return higher(ids[i], ids[j]); });
        for (size_t i : candidates) {
            auto victim = s.held.end();
            for (auto it = s.held.begin(); it != s.held.end(); ++it) {
                if (*it < 0) { victim = it; break; }
                if (s.previous[(size_t) *it]) continue;
                if (victim == s.held.end() || higher(*victim, *it)) victim = it;
            }
            if (victim == s.held.end() || (*victim >= 0 && !higher(ids[i], *victim))) break;
            *victim = ids[i];
            result.access[i].slot = s.first + (int) (victim - s.held.begin());
        }
        return result;
    }
    bool ready() const { return !state_.empty(); }
private:
    struct Layer {
        int first = 0;
        std::vector<int> held;
        std::vector<float> frequency;
        std::vector<bool> previous;
    };
    std::vector<Layer> state_;
};

} // namespace hy4_full
