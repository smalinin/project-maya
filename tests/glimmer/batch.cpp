// CUDA regression test. Keep batch shapes fixed and perturb one request at
// a time. Both DFlash and target outputs of the other must remain identical.
#include "model.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>

using namespace std;
using namespace glimmer;

static void prefill(Engine &engine, const Tokens &prompt) {
    for (size_t i = 0; i < prompt.size(); i += 512)
        engine.run(span(prompt).subspan(i, min<size_t>(512, prompt.size() - i)), i, false);
}

static void compare(const Decode &expected, const Decode &actual) {
    if (expected.block != actual.block || expected.logits != actual.logits ||
        expected.features != actual.features)
        throw runtime_error("another request changed proposals, logits or target features");
}

static void compare_solo(Decode &step) {
    auto solo = step.engine->run(step.block, step.start, true, true);
    double xy = 0, xx = 0, yy = 0;
    for (size_t i = 0; i < solo.size(); ++i) {
        double x = solo[i], y = step.logits.at(i);
        xy += x * y;
        xx += x * x;
        yy += y * y;
    }
    const double similarity = xy / sqrt(xx * yy);
    cout << "start=" << step.start << " rows=" << step.block.size() << " cosine=" << similarity << endl;
    if (!(similarity > 0.999))
        throw runtime_error("packed verification disagrees with isolated verification");
}

int main(int argc, char **argv) {
    if (argc != 4)
        throw runtime_error("expected model.gguf draft.gguf prompt.ids");
    Options opt;
    opt.path = argv[1];
    opt.draft = argv[2];
    opt.parallel = opt.batch_decode = 2;
    Model model(opt);
    auto plan = model.plan();
    Engine a(model, plan), b(model, plan, &a);
    ifstream in(argv[3]);
    Tokens seed;
    for (int id; in >> id;)
        seed.push_back(id);
    if (seed.empty())
        throw runtime_error("empty prompt");
    Tokens one(3011), two(249);
    for (size_t i = 0; i < one.size(); ++i)
        one[i] = seed[i % seed.size()];
    for (size_t i = 0; i < two.size(); ++i)
        two[i] = seed[i % seed.size()];

    auto run = [&](int x, int y) {
        one.back() = x;
        two.back() = y;
        prefill(a, one);
        prefill(b, two);
        Decode left{&a, int(one.size()), 4, {x}}, right{&b, int(two.size()), 2, {y}};
        Decode *group[]{&left, &right};
        Engine::decode(group);
        compare_solo(left);
        compare_solo(right);
        // Accept different numbers of rows. The next step injects only these rows.
        int keep = min(2, int(left.block.size()));
        left.features.resize(keep * 5 * E);
        right.features.resize(5 * E);
        Decode next_a{&a, left.start + keep, 1, {x}, {}, left.features};
        Decode next_b{&b, right.start + 1, 4, {y}, {}, right.features};
        Decode *next[]{&next_b, &next_a};
        Engine::decode(next);
        return array<Decode, 4>{move(left), move(right), move(next_a), move(next_b)};
    };
    auto ref = run(22, 23);
    auto changed_b = run(22, 113);
    compare(ref[0], changed_b[0]);
    compare(ref[2], changed_b[2]);
    auto changed_a = run(52, 23);
    compare(ref[1], changed_a[1]);
    compare(ref[3], changed_a[3]);
    cout << "Glimmer batch isolation OK" << endl;
}
