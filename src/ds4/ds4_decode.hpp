// Device-independent decisions for single-sequence DeepSeek decode.
#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

namespace maya::ds4::decode {

// A pair waits for its slower member twice per layer. Rough relative layer cost:
// half the work plus the unsplit work and both reductions. The coefficient is
// an estimate for PCIe pairs, not a measured time. The ordinary TP calibration
// can still benchmark and override the width for an individual machine.
inline double layer_time(int width, double slowest) {
    return slowest * (width == 2 ? 0.77 : 1.0);
}

// A single token visits every stage. Prefer the least total time, with a
// quadratic load penalty so a single pair does not bottleneck prompt chunks.
// Only compete among *resident* splits. Never introduce extra streaming to
// improve this estimate; an empty result keeps the old streaming plan.
template<class Fits>
std::vector<int> resident_split(int layers, const std::vector<double>& time, Fits fits) {
    const int groups = (int) time.size();
    if (groups < 2 || groups > layers) return {};
    const double inf = 1e100;
    std::vector<double> prev(layers + 1, inf), next(layers + 1);
    std::vector<std::vector<int>> cut(groups, std::vector<int>(layers + 1, -1));
    prev[0] = 0;
    for (int i = 0; i < groups; ++i) {
        std::fill(next.begin(), next.end(), inf);
        for (int b = i + 1; b <= layers - (groups - i - 1); ++b) {
            for (int a = i; a < b; ++a) {
                if (prev[a] == inf || !fits(i, a, b)) continue;
                const double load = (b - a) * time[i];
                const double v = prev[a] + load + 0.15 * load * load * groups / layers;
                if (v < next[b]) {
                    next[b] = v;
                    cut[i][b] = a;
                }
            }
        }
        prev.swap(next);
    }
    if (prev[layers] == inf) return {};
    std::vector<int> n(groups);
    for (int i = groups - 1, b = layers; i >= 0; --i) {
        const int a = cut[i][b];
        n[i] = b - a;
        b = a;
    }
    return n;
}

inline bool fits_every_member(const std::vector<double>& room, const std::vector<double>& need) {
    if (need.size() != room.size() || room.empty()) return false;
    for (size_t i = 0; i < room.size(); ++i)
        if (need[i] > room[i]) return false;
    return true;
}

}  // namespace maya::ds4::decode
