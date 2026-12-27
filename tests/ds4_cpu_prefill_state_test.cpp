// Report the first failing device and stream during a stop.
#include "../src/ds4/ds4_cpu_prefill_state.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <thread>
#include <vector>

using namespace maya::ds4;

#define CHECK(cond)                                                                                   \
    do {                                                                                              \
        if (!(cond)) {                                                                                \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                      \
            std::exit(1);                                                                             \
        }                                                                                             \
    } while (0)

namespace {

void test_drain_fault_diagnostics() {
    // 1. Formatters for cuda_error, drain_timeout, and flow_retire carry all diagnostic fields.
    {
        DrainFaultInfo info;
        info.kind = DrainFaultKind::kCudaError;
        info.cuda_err = 700;
        info.cuda_name = "cudaErrorIllegalAddress";
        info.cuda_msg = "an illegal memory access was encountered";
        info.dev_id = 1;
        info.stream_label = "st";
        info.chunk_idx = 3;
        info.layer_first = 0;
        info.layer_last = 60;
        info.at_layer = 17;
        info.stage = "forward_chunks";
        const std::string s = format_drain_fault(info);
        CHECK(s.find("kind=cuda_error") != std::string::npos);
        CHECK(s.find("cuda=cudaErrorIllegalAddress (700: an illegal memory access was encountered)") != std::string::npos);
        CHECK(s.find("dev=1") != std::string::npos);
        CHECK(s.find("stream=st") != std::string::npos);
        CHECK(s.find("chunk=3") != std::string::npos);
        CHECK(s.find("layers=0..60") != std::string::npos);
        CHECK(s.find("at_layer=17") != std::string::npos);
        CHECK(s.find("stage=forward_chunks") != std::string::npos);
    }
    {
        DrainFaultInfo info;
        info.kind = DrainFaultKind::kDrainTimeout;
        info.dev_id = 0;
        info.stream_label = "hand_st";
        info.chunk_idx = 1;
        info.layer_first = 0;
        info.layer_last = 30;
        info.stage = "halt_end";
        const std::string s = format_drain_fault(info);
        CHECK(s.find("kind=drain_timeout") != std::string::npos);
        CHECK(s.find("cuda=") == std::string::npos);
        CHECK(s.find("dev=0") != std::string::npos);
        CHECK(s.find("stream=hand_st") != std::string::npos);
        CHECK(s.find("chunk=1") != std::string::npos);
        CHECK(s.find("layers=0..30") != std::string::npos);
        CHECK(s.find("stage=halt_end") != std::string::npos);
    }
    {
        DrainFaultInfo info;
        info.kind = DrainFaultKind::kFlowRetire;
        info.dev_id = 2;
        info.stream_label = "flow_retire";
        info.chunk_idx = 4;
        info.stage = "forward_chunks";
        const std::string s = format_drain_fault(info);
        CHECK(s.find("kind=flow_retire") != std::string::npos);
        CHECK(s.find("dev=2") != std::string::npos);
        CHECK(s.find("stream=flow_retire") != std::string::npos);
        CHECK(s.find("layers=none") != std::string::npos);
    }

    // 2. FirstDrainFault latches only the earliest fault and ignores subsequent cascade failures.
    {
        FirstDrainFault latch;
        CHECK(!latch.has_fault());
        CHECK(latch.format().empty());
        DrainFaultInfo none;
        CHECK(!latch.record(none));
        CHECK(!latch.has_fault());

        DrainFaultInfo first;
        first.kind = DrainFaultKind::kCudaError;
        first.cuda_err = 700;
        first.cuda_name = "cudaErrorIllegalAddress";
        first.cuda_msg = "illegal address";
        first.dev_id = 1;
        first.stream_label = "ar_s";
        first.chunk_idx = 2;
        first.layer_first = 30;
        first.layer_last = 60;
        first.at_layer = 42;
        first.stage = "forward_chunks";

        DrainFaultInfo second;
        second.kind = DrainFaultKind::kDrainTimeout;
        second.dev_id = 0;
        second.stream_label = "st";
        second.chunk_idx = 2;
        second.stage = "halt_end";

        CHECK(latch.record(first));
        CHECK(!latch.record(second));
        CHECK(latch.has_fault());
        const DrainFaultInfo got = latch.get();
        CHECK(got.kind == DrainFaultKind::kCudaError);
        CHECK(got.cuda_err == 700);
        CHECK(got.dev_id == 1);
        CHECK(got.stream_label == "ar_s");
        CHECK(got.at_layer == 42);
        CHECK(latch.format().find("stream=ar_s") != std::string::npos);
    }

    // 3. Concurrent reporters: exactly one wins the latch.
    {
        FirstDrainFault latch;
        std::atomic<int> wins{0};
        std::vector<std::thread> ths;
        for (int i = 0; i < 8; ++i) {
            ths.emplace_back([&, i] {
                DrainFaultInfo info;
                info.kind = DrainFaultKind::kCudaError;
                info.cuda_err = 700 + i;
                info.cuda_name = "cudaErrorIllegalAddress";
                info.dev_id = i;
                info.stream_label = "st";
                if (latch.record(info)) wins.fetch_add(1, std::memory_order_relaxed);
            });
        }
        for (auto& t : ths) t.join();
        CHECK(wins.load() == 1);
        CHECK(latch.has_fault());
        CHECK(latch.get().cuda_err >= 700 && latch.get().cuda_err < 708);
    }

    // 4. drain_labeled_streams_bounded reports exact stream label, failure kind, and error code.
    {
        int s0 = 0, s1 = 1, s2 = 2;
        const LabeledStream<const int*> streams[3] = {
            {&s0, "st"},
            {&s1, "cs"},
            {&s2, "hand_st"},
        };
        std::string got_label;
        DrainFaultKind got_kind = DrainFaultKind::kNone;
        int got_code = 0;
        const bool ok = drain_labeled_streams_bounded(
            streams,
            [](const int* s, int& out_code) {
                if (*s == 0) return StreamPollStatus::kDone;
                if (*s == 1) {
                    out_code = 700;
                    return StreamPollStatus::kError;
                }
                return StreamPollStatus::kPending;
            },
            [] {},
            [&](const char* label, DrainFaultKind kind, int err_code) {
                got_label = label;
                got_kind = kind;
                got_code = err_code;
            },
            std::chrono::steady_clock::now() + std::chrono::seconds(2), /*stop_on_error=*/true);
        CHECK(!ok);
        CHECK(got_label == "cs");
        CHECK(got_kind == DrainFaultKind::kCudaError);
        CHECK(got_code == 700);
    }
    {
        int s0 = 0, s1 = 1;
        const LabeledStream<const int*> streams[2] = {
            {&s0, "st"},
            {&s1, "ar_s"},
        };
        std::string got_label;
        DrainFaultKind got_kind = DrainFaultKind::kNone;
        int got_code = -1;
        const bool ok = drain_labeled_streams_bounded(
            streams,
            [](const int* s, int&) {
                return *s == 0 ? StreamPollStatus::kDone : StreamPollStatus::kPending;
            },
            [] {},
            [&](const char* label, DrainFaultKind kind, int err_code) {
                got_label = label;
                got_kind = kind;
                got_code = err_code;
            },
            std::chrono::steady_clock::now() + std::chrono::milliseconds(15), /*stop_on_error=*/true);
        CHECK(!ok);
        CHECK(got_label == "ar_s");
        CHECK(got_kind == DrainFaultKind::kDrainTimeout);
        CHECK(got_code == 0);
    }
}

}  // namespace

int main() {
    test_drain_fault_diagnostics();
}
