#pragma once

#include "ergo_pack.hpp"

#include <atomic>
#include <iosfwd>
#include <span>

namespace ergo {

uint64_t expert_model_fingerprint(const Pack&);

class ExpertProfile {
public:
    ExpertProfile(const Pack&, const std::filesystem::path& input, const std::filesystem::path& output);

    bool loaded() const { return loaded_; }
    bool learning() const { return !output_.empty(); }
    std::vector<int> ranked(size_t layer, int slots) const;
    // Redistribute existing resident bytes only within a GPU and expert size.
    void redistribute(Placement&) const;
    void report_redistribution(std::ostream&, const Placement&, std::span<const int> before) const;
    void observe(size_t layer, std::span<const int> ids, bool decode);
    void save();
    void report(std::ostream&, const Placement&) const;

private:
    const Pack& pack_;
    uint64_t stamp_;
    std::filesystem::path output_;
    std::vector<uint64_t> prefill_, decode_;
    bool loaded_{};
    std::atomic<bool> dirty_{};
};

} // namespace ergo
