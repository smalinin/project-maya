#include "../src/ds4/ds4_decode.hpp"
#include "../src/ds4/ds4_draft_tune.hpp"
#include <cstdio>
#include <limits>
#include <numeric>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); return 1; } } while (0)
int main() {
    using namespace maya::ds4::decode;
    using Tune = maya::ds4::DraftTune;
    const auto plan = resident_split(40, {layer_time(2, 1), layer_time(2, 1), 1.0, 1.22},
                                      [](int, int, int) { return true; });
    CHECK(plan.size() == 4 && plan[0] == 18 && plan[1] == 18 && plan[2] == 3 && plan[3] == 1);
    const auto capped = resident_split(40, {0.7, 0.7, 1, 1.2}, [](int i, int a, int b) {
        return b - a <= (i == 0 ? 9 : 14);
    });
    CHECK(capped.size() == 4 && capped[0] <= 9 && std::accumulate(capped.begin(), capped.end(), 0) == 40);
    CHECK(resident_split(40, {1, 1, 1}, [](int, int a, int b) { return b - a <= 12; }).empty());
    CHECK(resident_split(2, {1, 1, 1}, [](int, int, int) { return true; }).empty());
    CHECK(fits_every_member({10, 12}, {9, 12}));
    CHECK(!fits_every_member({10, 12}, {11, 10}));
    Tune tune;
    auto& short_ctx = tune.band(8191, 0);
    for (int i = 0; i < 96; ++i) {
        auto mode = short_ctx.choose();
        // Wide accepts more tokens, but costs too much. Cost wins on tokens/ms.
        short_ctx.observe(mode, mode == Tune::Wide ? 4 : 2,
                          mode == Tune::Wide ? 40 : mode == Tune::Cost ? 12 : 20);
    }
    CHECK(short_ctx.best == Tune::Cost);
    CHECK(tune.band(8192, 0).rounds == 0 && tune.band(8191, 1).rounds == 0);
    CHECK(&tune.band(65536, 1) != &tune.band(65535, 1));
    short_ctx.observe(Tune::Wide, 1, std::numeric_limits<double>::infinity());
    CHECK(short_ctx.rounds == 96);
    for (int i = 0; i < 2000; ++i) {
        const auto mode = short_ctx.choose();
        short_ctx.observe(mode, mode == Tune::Wide ? 4 : 0, 15);
    }
    CHECK(short_ctx.best == Tune::Wide);
    std::puts("ds4_decode_test: ok");
}
