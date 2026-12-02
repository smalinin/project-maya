#ifdef NDEBUG
#undef NDEBUG
#endif
#include "step5_stage_cache.hpp"
#include <cassert>
#include <deque>
#include <random>
#include <utility>

int main() {
    step5::StageCacheIndex index;
    assert(index.slots() == 0);
    index.size(2);
    auto a = index.touch(1,3), b = index.touch(2,3);
    assert(!a.hit && !b.hit && a.slot != b.slot);
    auto aa = index.touch(1,3);
    assert(aa.hit && aa.slot == a.slot);
    auto c = index.touch(2,4);
    assert(!c.hit && c.slot == b.slot);
    assert(index.touch(2,4).hit);
    assert(!index.touch(2,3).hit);
    index.clear();
    assert(index.slots() == 2 && !index.touch(2,4).hit);
    assert(index.touch(2,4).hit);

    constexpr size_t n = 16;
    index.size(n);
    std::mt19937 rng(3417);
    std::deque<std::pair<int,int>> fifo;
    std::vector<std::pair<int,int>> physical(n, {-1,-1});
    for (int i = 0; i < 80'000; ++i) {
        if (i % 1307 == 0) {
            fifo.clear();
            index.clear();
            std::fill(physical.begin(), physical.end(), std::pair{-1,-1});
        }
        std::pair key{int(rng() % 3), int(rng() % 13)};
        auto it = std::find(fifo.begin(), fifo.end(), key);
        const auto actual = index.touch(key.first, key.second);
        assert(actual.slot < n && actual.hit == (it != fifo.end()));
        if (it != fifo.end()) {
            assert(physical[actual.slot] == key);
            fifo.erase(it);
        } else if (fifo.size() == n) {
            assert(physical[actual.slot] == fifo.front());
            fifo.pop_front();
        } else {
            assert(physical[actual.slot].first < 0);
        }
        physical[actual.slot] = key;
        fifo.push_back(key);
    }
}
