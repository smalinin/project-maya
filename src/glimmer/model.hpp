#pragma once
#include "maya/artifact/gguf_reader.hpp"
#include <memory>
#include <span>

namespace glimmer {
constexpr int E = 6656, FF = 19968, H = 32, KV = 2, D = 128, V = 202048, N = 52, W = 2048;
using Tokens = std::vector<int32_t>;
struct Options {
    std::string path, draft, vision, split = "auto";
    int ctx = 8192, chunk = 512, reserve = 1024;
    Tokens devices{0};
    bool full = false;
    // Leave room to roll back a partial prefill chunk and one verification block.
    int ring() const { return (W + chunk + 16 + 255) / 256 * 256; }
    int nmax = 4, parallel = 1;
    float pmin = 0;
};
struct Part {
    int gpu, first, end;
    uint64_t weights, cache;
};
struct Companion;
struct Model {
    std::shared_ptr<Companion> draft, vision;
    uint64_t draft_bytes = 0, vision_bytes = 0;
    Options opt;
    maya::GgufFile file;
    bool local[N];
    float eps, base, scale, cap;
    uint64_t bytes[N]{}, emb = 0, out = 0;
    explicit Model(Options o);
    int slots(bool sw) const;
    std::vector<Part> plan() const;
};
struct Stage;
struct Draft;
struct Vision;
class Engine {
    std::vector<std::unique_ptr<Stage>> stages;
    std::unique_ptr<Draft> draft;
    std::unique_ptr<Vision> vision;

  public:
    // Secondary execution contexts borrow immutable weights from the first,
    // which must outlive them. CUDA streams, graphs and caches are private.
    explicit Engine(const Model &m, const std::vector<Part> &plan, const Engine *owner = nullptr);
    ~Engine();
    void report() const;
    std::vector<float> run(std::span<const int32_t> ids, int pos, bool logits = true, bool verify = false,
                           std::span<const float> media = {});
    std::vector<float> encode(int width, int height, int frames, std::span<const uint8_t> rgb);
    Tokens predict(int anchor, int start, int count);
    void commit(int pos, int n);
};
Tokens parse_numbers(const std::string &value);
} // namespace glimmer
