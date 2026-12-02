#pragma once
#include <algorithm>
#include <array>
#include <cstdint>

namespace step5 {
// The verifier still decides every committed token. This policy only chooses how
// many positions to propose. A fresh request starts at the configured maximum.
struct AdaptiveDraft {
    int width;
    int maximum;
    int full = 0;
    int changes = 0;
    std::array<float, 3> acceptance{};
    std::array<uint32_t, 3> observations{};

    explicit AdaptiveDraft(int n) : width(std::clamp(n, 0, 3)), maximum(width) {}

    void observe(int proposed, int accepted) {
        // Do not count batches shortened by EOS, a budget or a small context tail.
        if (proposed != width || proposed < 1 || accepted < 0 || accepted > proposed) return;
        for (int i = 0; i < proposed; ++i) {
            const float seen = i < accepted ? 1.f : 0.f;
            acceptance[i] = observations[i] ? .75f * acceptance[i] + .25f * seen : seen;
            if (observations[i] < 4) ++observations[i];
        }
        if (accepted == proposed) {
            if (++full == 4) {
                if (width < maximum) {
                    observations[width] = 0;
                    ++width;
                    ++changes;
                }
                full = 0;
            }
        } else {
            full = 0;
            if (width > 1 && observations[width-1] >= 4 && acceptance[width-1] < .55f) {
                --width;
                ++changes;
            }
        }
    }
};
}
