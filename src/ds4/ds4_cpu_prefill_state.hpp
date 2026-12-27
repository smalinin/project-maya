#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace maya::ds4 {

// Diagnostics shared by the device workers when a request is stopped.
enum class StreamPollStatus { kDone = 0, kPending = 1, kError = 2 };

enum class DrainFaultKind { kNone = 0, kCudaError = 1, kDrainTimeout = 2, kFlowRetire = 3 };

inline const char* drain_fault_kind_name(DrainFaultKind kind) {
    switch (kind) {
        case DrainFaultKind::kCudaError: return "cuda_error";
        case DrainFaultKind::kDrainTimeout: return "drain_timeout";
        case DrainFaultKind::kFlowRetire: return "flow_retire";
        default: return "none";
    }
}

struct DrainFaultInfo {
    DrainFaultKind kind = DrainFaultKind::kNone;
    int cuda_err = 0;
    std::string cuda_name;
    std::string cuda_msg;
    int dev_id = -1;
    std::string stream_label;
    int chunk_idx = -1;
    int layer_first = -1;
    int layer_last = -1;
    int at_layer = -1;
    std::string stage;
};

inline std::string format_drain_fault(const DrainFaultInfo& info) {
    std::string out = std::string("kind=") + drain_fault_kind_name(info.kind);
    if (info.cuda_err != 0 || !info.cuda_name.empty() || !info.cuda_msg.empty()) {
        out += " cuda=";
        out += !info.cuda_name.empty() ? info.cuda_name : "unknown";
        char buf[64];
        std::snprintf(buf, sizeof buf, " (%d", info.cuda_err);
        out += buf;
        if (!info.cuda_msg.empty()) {
            out += ": ";
            out += info.cuda_msg;
        }
        out += ")";
    }
    char num[128];
    std::snprintf(num, sizeof num, " dev=%d stream=", info.dev_id);
    out += num;
    out += !info.stream_label.empty() ? info.stream_label : "unknown";
    std::snprintf(num, sizeof num, " chunk=%d", info.chunk_idx);
    out += num;
    if (info.layer_first >= 0 && info.layer_last >= info.layer_first) {
        std::snprintf(num, sizeof num, " layers=%d..%d", info.layer_first, info.layer_last);
        out += num;
    } else {
        out += " layers=none";
    }
    if (info.at_layer >= 0) {
        std::snprintf(num, sizeof num, " at_layer=%d", info.at_layer);
        out += num;
    }
    if (!info.stage.empty()) {
        out += " stage=";
        out += info.stage;
    }
    return out;
}

// Thread-safe first-fault latch: preserves the earliest non-success drain fault across concurrent GPU ranks
// so later cascade errors never overwrite the root failure site.
class FirstDrainFault {
public:
    bool record(const DrainFaultInfo& info) {
        if (info.kind == DrainFaultKind::kNone) return false;
        std::lock_guard<std::mutex> lk(mu_);
        if (has_fault_.load(std::memory_order_relaxed)) return false;
        info_ = info;
        has_fault_.store(true, std::memory_order_release);
        return true;
    }
    bool has_fault() const { return has_fault_.load(std::memory_order_acquire); }
    DrainFaultInfo get() const {
        std::lock_guard<std::mutex> lk(mu_);
        return info_;
    }
    std::string format() const {
        std::lock_guard<std::mutex> lk(mu_);
        if (!has_fault_.load(std::memory_order_relaxed)) return {};
        return format_drain_fault(info_);
    }

private:
    mutable std::mutex mu_;
    std::atomic<bool> has_fault_{false};
    DrainFaultInfo info_{};
};

template <class StreamT>
struct LabeledStream {
    StreamT stream{};
    const char* label = "";
};

// Bounded stream drain over a sequence of labeled streams. Preserves the exact stream label, failure kind
// (cuda_error vs drain_timeout), and raw error code of the first failing stream.
template <class StreamRange, class QueryFn, class WakeFn, class OnFaultFn>
bool drain_labeled_streams_bounded(const StreamRange& streams, QueryFn&& query_stream, WakeFn&& wake_aborted,
                                   OnFaultFn&& on_first_fault, std::chrono::steady_clock::time_point deadline,
                                   bool stop_on_error) {
    bool all_ok = true;
    bool notified = false;
    auto report_fault = [&](const char* label, DrainFaultKind kind, int err_code) {
        all_ok = false;
        if (!notified) {
            notified = true;
            on_first_fault(label != nullptr ? label : "unknown", kind, err_code);
        }
    };
    for (const auto& entry : streams) {
        if (entry.stream == nullptr) continue;
        for (;;) {
            wake_aborted();
            int err_code = 0;
            const StreamPollStatus status = query_stream(entry.stream, err_code);
            if (status == StreamPollStatus::kDone) break;
            if (status == StreamPollStatus::kError) {
                report_fault(entry.label, DrainFaultKind::kCudaError, err_code);
                if (stop_on_error) return false;
                break;
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                report_fault(entry.label, DrainFaultKind::kDrainTimeout, 0);
                if (stop_on_error) return false;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    return all_ok;
}

}  // namespace maya::ds4
