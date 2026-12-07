// Request-local DSpark trial / pause controller. All costs are wall ms measured by the caller.
// Compare total draft + target work divided by tokens emitted, not the fraction of proposals accepted.
#pragma once

#include <algorithm>
#include <cmath>

namespace mm3 {
class DraftGate {
  public:
    bool wants_draft() const { return plain_n_ >= kPlainProbes && wait_ == 0; }

    // An empty proposal still gives a target-only latency sample, excluding the draft's expense.
    void plain(double ms, bool without_draft) {
        if (without_draft) {
            ++skipped_;
            if (wait_ > 0) --wait_;
        }
        if (ms > 0 && std::isfinite(ms)) {
            if (plain_n_ == 0) plain_ms_ = ms;
            else plain_ms_ += (ms - plain_ms_) / (plain_n_ < kPlainProbes ? plain_n_ + 1 : 8);
            ++plain_n_;
        }
    }

    // One anchor token plus whatever the target actually kept. An empty proposal still costs a draft call.
    void draft(double ms, int tokens) {
        ++calls_;
        if (!(ms > 0) || !std::isfinite(ms) || tokens <= 0) return;
        batch_ms_ += ms;
        batch_tokens_ += tokens;
        if (++batch_n_ < trial_) return;
        last_cost_ = batch_ms_ / batch_tokens_;
        batch_ms_ = 0;
        batch_tokens_ = batch_n_ = 0;
        // Hysteresis: continue a working mode through small timing changes, but require a clear win on re-entry.
        const bool loss = last_cost_ > plain_ms_ * (probing_ ? 0.97 : 1.03);
        if (loss) {
            ++pauses_;
            wait_ = next_wait_;
            next_wait_ = std::min(next_wait_ * 2, kMaxWait);
            probing_ = true;
            trial_ = kRetryDrafts;
        } else {
            next_wait_ = kInitialWait;
            probing_ = false;
            trial_ = kInitialDrafts;
        }
    }

    int calls() const { return calls_; }
    int skipped() const { return skipped_; }
    int pauses() const { return pauses_; }
    double plain_ms() const { return plain_ms_; }
    double last_cost() const { return last_cost_; }

  private:
    static constexpr int kPlainProbes = 3, kInitialDrafts = 6, kRetryDrafts = 4;
    static constexpr int kInitialWait = 32, kMaxWait = 128;
    double plain_ms_ = 0, batch_ms_ = 0, last_cost_ = 0;
    int plain_n_ = 0, batch_n_ = 0, batch_tokens_ = 0, trial_ = kInitialDrafts;
    int wait_ = 0, next_wait_ = kInitialWait, calls_ = 0, skipped_ = 0, pauses_ = 0;
    bool probing_ = false;
};
}  // namespace mm3
