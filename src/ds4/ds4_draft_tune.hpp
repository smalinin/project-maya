// Online comparison of DSpark policies for a single conversation. Inputs are
// committed token counts and wall time, including drafting and verification.
#pragma once
#include <algorithm>
#include <cmath>

namespace maya::ds4 {
struct DraftTune {
    enum Mode { Standard, Wide, Cost, Count };
    struct Band {
        struct Stats {
            double ms = 0, tokens = 0;
            int samples = 0;
            double rate() const { return ms > 0 ? tokens / ms : 0; }
        };
        Stats stats[Count]{};
        int rounds = 0;
        Mode best = Standard;

        Mode choose() const {
            // Interleave probes so one easy stretch of code cannot fill a whole arm.
            if (rounds < 36) return Mode(rounds % Count);
            if (rounds % 16 == 0) return Mode((rounds / 16) % Count);
            return best;
        }
        void observe(Mode mode, int accepted, double ms) {
            if (!(ms > 0) || !std::isfinite(ms)) return;
            Stats& s = stats[mode];
            // Bound cold reads and scheduler stalls. Forget old workload phases.
            if (s.samples >= 4) ms = std::min(ms, 3 * s.ms / std::min(64, s.samples));
            const double decay = s.samples >= 64 ? 63.0 / 64 : 1;
            s.ms = decay * s.ms + ms;
            s.tokens = decay * s.tokens + accepted + 1;
            ++s.samples;
            if (++rounds >= 36)
                for (int i = 0; i < Count; ++i)
                    if (stats[i].rate() > 1.03 * stats[best].rate()) best = Mode(i);
        }
    };
    Band bands[2][3]{};
    Band& band(long long pos, float temperature) {
        return bands[temperature > 0][pos < 8192 ? 0 : pos < 65536 ? 1 : 2];
    }
    static const char* name(Mode m) {
        return m == Standard ? "0.50" : m == Wide ? "0.35" : "cost";
    }
};
}  // namespace maya::ds4
