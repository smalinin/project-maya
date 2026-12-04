#ifdef NDEBUG
#undef NDEBUG
#endif
#include "step5_stage_cache.hpp"
#include "step5_prefill_cache.hpp"
#include <cassert>
#include <deque>
#include <random>
#include <utility>

static void prefill_test() {
    step5::PrefillCacheIndex index;
    const int missing[] = {4,4,0};
    index.configure(missing,4);
    assert(index.slots()==4 && !index.holds_layer(2));
    const uint16_t first[] = {8,3,2,0};
    auto a=index.batch(0,0,8,first,true,true);
    auto b=index.batch(1,0,8,first,true,true);
    assert(a.requested==3 && !a.adjacent && a.access[2].slot<0);
    assert(a.access[0].slot==0 && a.access[1].slot==1);
    assert(b.access[0].slot==2 && b.access[1].slot==3);

    const uint16_t next[] = {4,0,1,55};
    auto c=index.batch(0,8,8,next,true,true);
    assert(c.adjacent==2 && c.access[0].hit && c.access[0].slot==0);
    // Expert 2 is a repeat but was not yet in VRAM. It gets the freed slot
    // before cold expert 3, without clobbering expert 0's pending hit.
    assert(!c.access[2].hit && c.access[2].slot==1 && c.access[3].slot<0);
    const auto d=index.batch(1,8,8,first,true,true);
    assert(d.access[0].hit && d.access[1].hit && d.access[0].slot==2);
    const uint16_t again[] = {0,0,2,7};
    auto e=index.batch(0,16,8,again,true,true);
    assert(e.adjacent==2 && e.access[2].hit && e.access[2].slot==1);
    assert(e.access[3].slot==0 && index.repeats(0)[2]==2);
    auto gap=index.batch(0,32,8,again,true,true);
    assert(gap.adjacent==0 && gap.access[2].hit && gap.access[3].hit);

    index.clear();
    assert(index.slots()==4 && index.repeats(0).empty());
    const auto observe=index.batch(0,0,8,again,false,true);
    assert(observe.access.empty() && observe.adjacent==0);
    const auto observe2=index.batch(0,8,8,again,false,true);
    assert(observe2.access.empty() && observe2.adjacent==2);
    const auto fresh=index.batch(0,16,8,again,true,true);
    assert(!fresh.access[2].hit && !fresh.access[3].hit);

    const int sparse[] = {1,2};
    index.configure(sparse,32);
    assert(index.slots()==3 && index.holds_layer(0) && index.holds_layer(1));
    index.configure(sparse,0);
    assert(index.slots()==0 && !index.holds_layer(0));
    assert(index.batch(0,0,8,again,true,true).access.empty());
}

static void adaptive_prefill_test() {
    step5::PrefillCacheIndex index;
    const int missing[]={4,4,0};
    const uint16_t hot[]={16,12,8,4},cold[]={2,0,0,0};
    index.configure(missing,4);
    index.clear(true);
    int prior=-1;
    for(int pos=0;pos<32;pos+=8){
        index.advance(pos,8);
        const auto batch=index.batch(0,pos,8,hot,true,false);
        if(prior>=0)assert(batch.access[0].hit&&batch.access[0].slot==prior);
        prior=batch.access[0].slot;
        const uint16_t rotating[]={uint16_t(pos==0?2:0),uint16_t(pos==8?2:0),
                                   uint16_t(pos==16?2:0),uint16_t(pos==24?2:0)};
        index.batch(1,pos,8,rotating,true,false);
    }
    index.advance(32,8);
    assert(index.slots()==4&&index.rebalances()==1&&index.quota(0)==4&&index.quota(1)==0);
    const auto expanded=index.batch(0,32,8,hot,true,false);
    assert(expanded.access[0].hit&&expanded.access[0].slot==prior&&expanded.access[1].hit);
    assert(!expanded.access[2].hit&&!expanded.access[3].hit);
    for(int i=0;i<4;++i){
        assert(expanded.access[i].slot>=0&&expanded.access[i].slot<4);
        for(int j=0;j<i;++j)assert(expanded.access[i].slot!=expanded.access[j].slot);
    }
    assert(index.batch(1,32,8,cold,true,false).access.empty());
    index.clear();
    assert(index.quota(0)==2&&index.quota(1)==2&&index.rebalances()==0);
}

int main() {
    prefill_test();
    adaptive_prefill_test();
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
