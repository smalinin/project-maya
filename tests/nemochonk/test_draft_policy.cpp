// Project Maya - nemochonk
//
// Unit tests for draft_policy repeatable mode (--repeatable / MAYA_NC_REPEATABLE=1):
// verifies that draft_policy decisions are 100% deterministic under injected wall-clock
// timing jitter when repeatable mode is enabled, while default mode continues to adapt
// to measured verify_ms / draft_ms timings.
#include "nc_draft.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>

namespace {

int g_fail = 0;

void check(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

bool exact_eq(double a, double b) {
    return a == b && std::isfinite(a) && std::isfinite(b);
}

void test_repeatable_ignores_timing_jitter() {
    nc::draft_policy pa;
    nc::draft_policy pb;
    pa.set_repeatable(true);
    pb.set_repeatable(true);

    check(pa.repeatable(), "pa.repeatable() should be true");
    check(pa.summary().find("repeatable") != std::string::npos, "summary() should indicate repeatable");

    const float step_p_high[8] = {0.95f, 0.90f, 0.85f, 0.78f, 0.70f, 0.62f, 0.55f, 0.48f};
    const float step_p_low[4]  = {0.60f, 0.45f, 0.30f, 0.20f};
    const int64_t contexts[5]  = {128, 4096, 10000, 70000, 512};

    for (int round = 0; round < 60; ++round) {
        const int64_t ctx = contexts[round % 5];
        pa.set_context(ctx);
        pb.set_context(ctx);

        // Compare all cost queries before observing
        for (int t = 1; t <= nc::draft_policy::kMaxT; ++t) {
            check(exact_eq(pa.row_ms(t), pb.row_ms(t)), "row_ms(t) must be bit-identical under repeatable");
        }
        check(exact_eq(pa.draft_step_ms(), pb.draft_step_ms()), "draft_step_ms() must be bit-identical");
        for (int k = 0; k < nc::draft_policy::kMaxT; ++k) {
            check(exact_eq(pa.mtp_draft_ms(k), pb.mtp_draft_ms(k)), "mtp_draft_ms(k) must be bit-identical");
        }
        check(exact_eq(pa.mtp_tps(), pb.mtp_tps()), "mtp_tps() must be bit-identical");

        // Compare all planning decisions
        const int ask_a = pa.plan_mtp_ask(8, 0);
        const int ask_b = pb.plan_mtp_ask(8, 0);
        check(ask_a == ask_b, "plan_mtp_ask() must match under injected timing jitter");

        const float mp_a = pa.plan_mtp_min_p(0.5f);
        const float mp_b = pb.plan_mtp_min_p(0.5f);
        check(mp_a == mp_b, "plan_mtp_min_p() must match under injected timing jitter");

        const float * sp = (round % 3 == 0) ? step_p_low : step_p_high;
        const int n_sp   = (round % 3 == 0) ? 4 : 8;
        const int tr_a   = pa.trim_mtp(sp, n_sp, 0);
        const int tr_b   = pb.trim_mtp(sp, n_sp, 0);
        check(tr_a == tr_b, "trim_mtp() must match under injected timing jitter");

        const int match = (round % 4 == 0) ? 3 : (round % 4 == 1) ? 5 : (round % 4 == 2) ? 8 : 16;
        const int lk_a  = pa.choose_lookup(8, 6, match, true, false);
        const int lk_b  = pb.choose_lookup(8, 6, match, true, false);
        check(lk_a == lk_b, "choose_lookup() must match under injected timing jitter");

        // Feed identical token/acceptance outcomes with wildly different wall-clock timings
        const double jitter_v_a = 12.0 + 0.3 * (double) (round % 7);
        const double jitter_d_a = 1.8 + 0.1 * (double) (round % 5);
        double       jitter_v_b = (round % 2 == 0) ? 0.05 : 2400.0;
        double       jitter_d_b = (round % 3 == 0) ? 0.0 : (round % 3 == 1 ? 850.0 : 0.002);
        if (round == 17) {
            jitter_v_b = std::numeric_limits<double>::quiet_NaN();
            jitter_d_b = std::numeric_limits<double>::infinity();
        }

        if (round % 5 == 0) {
            const int offered  = 4;
            const int accepted = (round % 10 == 0) ? 4 : 2;
            pa.observe_lookup(offered, accepted, match, jitter_v_a);
            pb.observe_lookup(offered, accepted, match, jitter_v_b);
        } else if (round % 7 == 0) {
            pa.observe_verify(1, jitter_v_a);
            pb.observe_verify(1, jitter_v_b);
        } else {
            const int offered   = std::min(n_sp, std::max(1, tr_a));
            const int accepted  = std::min(offered, (round % 3 == 0) ? 1 : (offered - 1));
            const int steps_run = std::max(1, offered);
            const int asked_k   = std::max(1, ask_a);
            pa.observe_mtp(sp, offered, accepted, steps_run, asked_k, jitter_d_a, jitter_v_a);
            pb.observe_mtp(sp, offered, accepted, steps_run, asked_k, jitter_d_b, jitter_v_b);
        }
    }
}

void test_repeatable_still_responds_to_acceptance() {
    nc::draft_policy p_good;
    nc::draft_policy p_bad;
    p_good.set_repeatable(true);
    p_bad.set_repeatable(true);

    const float sp[6] = {0.92f, 0.90f, 0.88f, 0.86f, 0.84f, 0.82f};
    for (int i = 0; i < 20; ++i) {
        p_good.observe_mtp(sp, 6, 6, 6, 6, 5.0, 20.0);
        p_bad.observe_mtp(sp, 6, 0, 6, 6, 5.0, 20.0);
    }

    check(p_good.mtp_tps() > p_bad.mtp_tps(), "repeatable policy should reflect higher acceptance in mtp_tps()");
    check(p_good.plan_mtp_ask(8, 0) > p_bad.plan_mtp_ask(8, 0),
          "repeatable policy should plan larger burst for high acceptance than zero acceptance");
}

void test_default_mode_unchanged() {
    nc::draft_policy p_fast;
    nc::draft_policy p_slow;
    check(!p_fast.repeatable(), "repeatable() must be false by default");

    for (int i = 0; i < 10; ++i) {
        p_fast.observe_verify(1, 5.0);
        p_fast.observe_verify(4, 6.0);
        p_fast.observe_draft_steps(3, 0.6);

        p_slow.observe_verify(1, 50.0);
        p_slow.observe_verify(4, 180.0);
        p_slow.observe_draft_steps(3, 45.0);
    }

    check(p_fast.row_ms(1) < 10.0 && p_slow.row_ms(1) > 40.0, "default mode should track measured verify_ms");
    check(p_fast.draft_step_ms() < 1.0 && p_slow.draft_step_ms() > 10.0,
          "default mode should track measured draft_ms");
}

void test_mtp_lockout_bounded_cooldown_and_recovery() {
    // Mixed lead+helper timings (e.g. RX 7900 XTX + Gorgon Halo): plain v1=13.0ms (~77 tok/s),
    // v2=15.0ms, v4=18.5ms, dstep=2.5ms. A hard-entropy stretch briefly dips mtp_tps below
    // 0.94 * plain_v and triggers lockout; once cooldown (16 plain rounds) expires, a 4-round
    // high-acceptance re-probe must unlock MTP and keep it active on the next segment.
    nc::draft_policy pol;
    for (int i = 0; i < 4; ++i) {
        pol.observe_verify(1, 13.0);
        pol.observe_verify(2, 15.0);
        pol.observe_verify(4, 18.5);
    }
    const float sp_low[2] = {0.40f, 0.35f};
    for (int i = 0; i < 16; ++i) {
        pol.observe_mtp(sp_low, 1, 0, 1, 1, 2.5, 15.0);  // 1 tok / 17.5ms = 57.1 tok/s < 72.3 tok/s
    }
    check(pol.plan_mtp_ask(6, 0) == 0, "hard-entropy stretch should engage temporary MTP lockout");

    // Lockout holds during the 16-round cooldown.
    for (int i = 0; i < 15; ++i) {
        pol.observe_verify(1, 13.0);
    }
    check(pol.plan_mtp_ask(6, 0) == 0, "MTP lockout should hold before cooldown expires");

    // On round 16 of cooldown, re-probe opens instead of waiting 256 rounds.
    pol.observe_verify(1, 13.0);
    check(pol.plan_mtp_ask(6, 0) >= 1, "MTP re-probe must open once 16-round cooldown expires");

    // 4-round segment-2 coding burst (~95+ tok/s) unlocks MTP and refreshes EMA so it stays unlocked.
    const float sp_hi[3] = {0.92f, 0.88f, 0.84f};
    for (int i = 0; i < 4; ++i) {
        check(pol.plan_mtp_ask(6, 0) >= 1, "re-probe must stay open for full 4-round probe burst");
        pol.observe_mtp(sp_hi, 3, 2, 3, 3, 7.5, 18.5);  // 3 tok / 26.0ms = 115.4 tok/s
    }
    check(pol.plan_mtp_ask(6, 0) >= 2, "successful re-probe must unlock MTP with multi-token ask");
    // Must not immediately re-lock on the next normal round.
    pol.observe_mtp(sp_hi, 3, 2, 3, 3, 7.5, 18.5);
    check(pol.plan_mtp_ask(6, 0) >= 2, "unlocked MTP must stay active after recovery");
}

void test_mtp_lockout_backoff_on_unprofitable_hardware() {
    // Heavy CPU-offload timings where even 100%-accepted MTP loses to plain decode:
    // plain v1=40ms (25 tok/s), v2=95ms, dstep=15ms -> 2 tok / 110ms = 18.2 tok/s < 23.5 tok/s.
    nc::draft_policy pol;
    for (int i = 0; i < 4; ++i) {
        pol.observe_verify(1, 40.0);
        pol.observe_verify(2, 95.0);
    }
    const float sp[1] = {0.95f};
    for (int i = 0; i < 16; ++i) {
        pol.observe_mtp(sp, 1, 1, 1, 1, 15.0, 95.0);
    }
    check(pol.plan_mtp_ask(4, 0) == 0, "unprofitable hardware should lock out MTP");

    // Expire initial 16-round cooldown, run 4-round re-probe that still loses -> backs off to 32 rounds.
    for (int i = 0; i < 16; ++i) {
        pol.observe_verify(1, 40.0);
    }
    check(pol.plan_mtp_ask(4, 0) >= 1, "initial cooldown expiry should allow re-probe");
    for (int i = 0; i < 4; ++i) {
        pol.observe_mtp(sp, 1, 1, 1, 1, 15.0, 95.0);
    }
    check(pol.plan_mtp_ask(4, 0) == 0, "failed re-probe must re-lock MTP");
    for (int i = 0; i < 24; ++i) {
        pol.observe_verify(1, 40.0);
    }
    check(pol.plan_mtp_ask(4, 0) == 0, "backed-off 32-round cooldown must still hold at round 24");
    for (int i = 0; i < 8; ++i) {
        pol.observe_verify(1, 40.0);
    }
    check(pol.plan_mtp_ask(4, 0) >= 1, "backed-off 32-round cooldown should re-probe at round 32");
}

void test_mtp_outlier_spike_and_warmup_do_not_lockout() {
    nc::draft_policy pol;
    for (int i = 0; i < 4; ++i) {
        pol.observe_verify(1, 13.0);
        pol.observe_verify(2, 15.0);
        pol.observe_verify(4, 18.5);
    }
    const float sp[3] = {0.90f, 0.85f, 0.80f};
    for (int i = 0; i < 16; ++i) {
        pol.observe_mtp(sp, 3, 2, 3, 3, 7.0, 18.5);
    }
    // Inject a warmup step (verify_ms=0) and a large transient latency spike (500ms).
    pol.observe_mtp(sp, 3, 0, 3, 3, 50.0, 0.0);
    pol.observe_mtp(sp, 3, 2, 3, 3, 7.0, 500.0);
    check(pol.plan_mtp_ask(6, 0) >= 2, "transient spike and warmup step must not falsely lock out MTP");

    // A short burst of 0-draft rounds while empirical mtp_tps is still profitable must tighten
    // burst depth to k=1 rather than silently returning 0 without engaging cooldown recovery.
    for (int i = 0; i < 6; ++i) {
        pol.observe_mtp(nullptr, 0, 0, 1, 3, 2.5, 13.0);
    }
    check(pol.plan_mtp_ask(6, 0) >= 1, "profitable MTP must tighten to k>=1 instead of silent 0-freeze");
}

}  // namespace

int main() {
    test_repeatable_ignores_timing_jitter();
    test_repeatable_still_responds_to_acceptance();
    test_mtp_lockout_bounded_cooldown_and_recovery();
    test_mtp_lockout_backoff_on_unprofitable_hardware();
    test_mtp_outlier_spike_and_warmup_do_not_lockout();
    test_default_mode_unchanged();

    if (g_fail > 0) {
        std::fprintf(stderr, "nc_test_draft_policy: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("nc_test_draft_policy: PASS\n");
    return 0;
}
