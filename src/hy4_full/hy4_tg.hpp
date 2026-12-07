#pragma once

#include "hy4_cost.hpp"

#include <array>

namespace hy4_full {

// Small, bounded calibration for serial TG. No timing barriers after the sample has been saved.
class DecodeSplitProfile {
public:
    static constexpr int warmup = 6, windows = 24;
    struct Layer {
        int gpu = -1;
        double ms = 0, cpu_ms = 0, misses = 0;
    };
    struct Handoff { double ms = 0; int count = 0; };
    DecodeSplitProfile(int layers, int gpus, std::string key, int experts = 0)
        : gpus_(gpus), experts_(experts), key_(std::move(key)), layers_((size_t) layers),
          routes_((size_t) layers * experts), edges_((size_t) gpus) {}
    bool recording() const { return observations_ < warmup + windows; }
    bool sampling() const { return recording() && observations_ >= warmup; }
    bool next() { return ++observations_ == warmup + windows; }
    void observe(int layer, int gpu, int rows, double ms, double cpu_ms, int misses) {
        auto& l = layers_[(size_t) layer];
        l.gpu = gpu;
        const double weight = 1.0 / (observations_ - warmup + 1);
        l.ms += (ms / rows - l.ms) * weight;
        l.cpu_ms += (cpu_ms / rows - l.cpu_ms) * weight;
        l.misses += ((double) misses / rows - l.misses) * weight;
    }
    void routes(int layer, const int* ids, int count) {
        for (int i = 0; i < count; ++i)
            if (ids[i] >= 0 && ids[i] < experts_) ++routes_[(size_t) layer * experts_ + ids[i]];
    }
    void handoff(int gpu, bool keys, double ms, int rows) {
        auto& e = edges_[(size_t) gpu][keys ? 1 : 0];
        e.ms += (ms / rows - e.ms) / ++e.count;
    }
    bool load(const std::string& path) {
        std::ifstream in(path);
        std::string magic, key;
        int layers = 0, experts = 0;
        if (!(in >> magic >> layers >> experts) || magic != "HY4TG2" || layers != (int) layers_.size() ||
            experts != experts_) return false;
        in.ignore(1000000, '\n');
        if (!std::getline(in, key) || key != key_) return false;
        auto next = layers_;
        for (auto& l : next) {
            if (!(in >> l.gpu >> l.ms >> l.cpu_ms >> l.misses) || l.gpu < 0 || l.gpu >= gpus_ ||
                !std::isfinite(l.ms) || !std::isfinite(l.cpu_ms) || !std::isfinite(l.misses) ||
                l.ms <= 0 || l.cpu_ms < 0 || l.misses < 0) return false;
        }
        auto routes = routes_;
        for (int& count : routes) if (!(in >> count) || count < 0 || count > 1000000) return false;
        auto edges = edges_;
        for (auto& gpu : edges)
            for (auto& e : gpu)
                if (!(in >> e.ms >> e.count) || !std::isfinite(e.ms) || e.ms < 0 || e.count < 0 || e.count > windows)
                    return false;
        layers_ = std::move(next);
        routes_ = std::move(routes);
        edges_ = std::move(edges);
        observations_ = warmup + windows;
        return true;
    }
    bool save(const std::string& path) const {
        std::ostringstream out;
        out << "HY4TG2 " << layers_.size() << ' ' << experts_ << '\n' << key_ << '\n' << std::setprecision(12);
        for (const auto& l : layers_) out << l.gpu << ' ' << l.ms << ' ' << l.cpu_ms << ' ' << l.misses << '\n';
        for (int count : routes_) out << count << ' ';
        out << '\n';
        for (const auto& gpu : edges_)
            for (const auto& e : gpu) out << e.ms << ' ' << e.count << '\n';
        return save_tuning_text(path, out.str());
    }
    const std::vector<Layer>& layers() const { return layers_; }
    const std::vector<int>& routes() const { return routes_; }
    double handoff_ms(int gpu, bool keys) const {
        const auto& e = edges_[(size_t) gpu];
        return e[keys ? 1 : 0].count ? e[keys ? 1 : 0].ms : e[keys ? 0 : 1].ms;
    }
private:
    int gpus_, experts_, observations_ = 0;
    std::string key_;
    std::vector<Layer> layers_;
    std::vector<int> routes_;
    std::vector<std::array<Handoff, 2>> edges_;
};

} // namespace hy4_full
