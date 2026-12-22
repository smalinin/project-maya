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
    // Allow one tile of end padding and one fully masked leading tile
    // for CUDA blocks assigned entirely to keys preceding the window.
    int scratch_width() const { return ring() + 512; }
    int nmax = 4, parallel = 1, batch_decode = 1;
    float pmin = 0;
};
struct Part {
    int gpu, first, end;
    uint64_t weights, cache, scratch, workspace;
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
class Engine;
// One speculative round. Only the request thread samples and confirms tokens.
struct Decode {
    Engine *engine;
    int start, count;
    Tokens block; // anchor, then zero or more proposals
    std::vector<float> logits;
    // In: confirmed taps from the previous batch. Out: unfiltered taps from
    // this batch, or empty when the local graph can be read by commit().
    std::vector<float> features;
};
class Engine {
    friend struct Draft;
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
    static void decode(std::span<Decode *> group);
    void commit(int pos, int n, std::span<const float> features = {});
    // Only the circular caches need a backup. Global attention rows stay in place.
    void transfer_window(std::vector<uint8_t> &data, bool restore);

  private:
    std::vector<float> capture(int n);
};
Tokens parse_numbers(const std::string &value);
} // namespace glimmer
