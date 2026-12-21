#pragma once
#include "maya/artifact/gguf_reader.hpp"
#include <memory>
#include <span>

namespace glimmer {
constexpr int E = 6656, FF = 19968, H = 32, KV = 2, D = 128, V = 202048, N = 52, W = 2048;
using Tokens = std::vector<int32_t>;
struct Options {
    std::string path, split = "auto";
    int ctx = 8192, chunk = 512, reserve = 1024;
    Tokens devices{0};
};
struct Part {
    int gpu, first, end;
    uint64_t weights, cache;
};
struct Model {
    Options opt;
    maya::GgufFile file;
    bool local[N];
    float eps, base, scale, cap;
    uint64_t bytes[N]{}, emb = 0, out = 0;
    explicit Model(Options o);
    int slots() const;
    std::vector<Part> plan() const;
};
struct Stage;
class Engine {
    std::vector<std::unique_ptr<Stage>> stages;

  public:
    explicit Engine(const Model &m, const std::vector<Part> &plan);
    ~Engine();
    std::vector<float> run(std::span<const int32_t> ids, int pos, bool logits = true);
};
Tokens parse_numbers(const std::string &value);
} // namespace glimmer
