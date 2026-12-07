#include "mm3_draft_gate.hpp"

#include <cstdio>
#include <cstdlib>

void check(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

void baseline(mm3::DraftGate& d) {
    for (int i = 0; i < 3; ++i) {
        check(!d.wants_draft(), "a plain baseline is required first");
        d.plain(30.0, true);
    }
    check(d.wants_draft(), "after three plain steps begin drafting");
}

int main() {
    mm3::DraftGate good;
    baseline(good);
    for (int i = 0; i < 18; ++i) {
        check(good.wants_draft(), "an efficient multi-token round must stay on");
        good.draft(75.0, 3);
    }
    check(good.pauses() == 0 && good.calls() == 18 && good.skipped() == 3, "good-run totals");

    mm3::DraftGate retry;
    baseline(retry);
    for (int i = 0; i < 6; ++i) {
        check(retry.wants_draft(), "the initial test window must finish");
        retry.plain(30.0, false);
        retry.draft(53.0, 1);
    }
    check(retry.skipped() == 3 && retry.pauses() == 1, "empty proposals are expensive, not independent skips");
    for (int k = 0; k < 2; ++k) {
        for (int i = 0; i < (32 << k); ++i) {
            check(!retry.wants_draft(), "the pause must last its whole scheduled interval");
            retry.plain(30.0, true);
        }
        for (int i = 0; i < 4; ++i) {
            check(retry.wants_draft(), "retry must check four rounds");
            retry.draft(k == 0 ? 90.0 : 70.0, k == 0 ? 2 : 3);
        }
    }
    check(retry.wants_draft() && retry.pauses() == 2 && retry.skipped() == 99 && retry.calls() == 14,
          "good retry must re-enable and repeated bad probes must back off");
    check(mm3::DraftGate{}.calls() == 0, "fresh requests must not inherit history");
    std::puts("mm3_draft_gate_test passed");
}
