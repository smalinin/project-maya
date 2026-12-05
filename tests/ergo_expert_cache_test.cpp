#include "ergo_expert_cache.hpp"

#include <iostream>

int main() {
    using ergo::ExpertCache;
    using ergo::fit_expert_cache;
    using ergo::PrefillExpertCache;
    using ergo::prefill_cache_share;
    // Same per-device budget, and no dynamic slots if all dense expert weights fit.
    if (fit_expert_cache(32,32,8,2) != 0 || fit_expert_cache(32,64,8,2) != 2 ||
        fit_expert_cache(15,64,8,2) != 1 || fit_expert_cache(7,64,8,2) != 0 ||
        fit_expert_cache(32,64,8,0) != 0 || fit_expert_cache(32,64,0,2) != 0)
        return 1;

    constexpr auto miss = ExpertCache::miss;
    ExpertCache empty(0,512), cache(2,512);
    if (empty.reserve()!=miss || cache.find(5)!=miss || cache.find(261)!=miss) return 2;
    const auto first = cache.reserve();
    cache.publish(first,5);
    const auto second = cache.reserve();
    if (second==first || cache.find(261)!=miss) return 3;
    cache.publish(second,261); // same expert ID as the first, different layer
    if (cache.find(261)!=second || cache.find(5)!=first) return 4;

    const auto victim = cache.reserve();
    if (victim!=second || cache.find(261)!=miss || cache.find(7)!=miss) return 5;
    // A partially submitted upload is not visible until publish.
    if (cache.reserve()!=victim) return 6;
    cache.publish(victim,7);
    if (cache.find(7)!=victim || cache.find(5)!=first) return 7;
    if (cache.reserve()!=victim || cache.find(7)!=miss) return 8;

    if (prefill_cache_share(64,32)!=32 || prefill_cache_share(20,32)!=20 || prefill_cache_share(64,0)!=0)
        return 9;
    PrefillExpertCache pp(2,512);
    pp.begin_batch();
    for (size_t key : {5,261,8}) {
        pp.observe(key);
        if (pp.reserve(key)!=miss) return 10; // no lookahead into the current batch
    }
    pp.end_batch();
    pp.begin_batch();
    const auto first_pp = pp.reserve(5);
    if (first_pp==miss || pp.find(5)!=miss || pp.reserve(5)!=first_pp) return 11;
    pp.publish(first_pp,5);
    const auto second_pp = pp.reserve(261);
    if (second_pp==miss || second_pp==first_pp) return 12;
    pp.publish(second_pp,261);
    pp.observe(5);
    for (int i = 0; i < 10; ++i) pp.observe(8); // many rows still count as one batch observation
    if (pp.reserve(8)!=miss || pp.find(5)!=first_pp || pp.find(261)!=second_pp) return 13;
    pp.end_batch();
    pp.begin_batch();
    if (pp.find(5)!=first_pp || pp.find(261)!=miss || pp.reserve(8)!=second_pp) return 14;
    pp.publish(second_pp,8);
    // Abandon an observation before commit and age out all earlier batches.
    pp.observe(7);
    for (int i = 0; i < 4; ++i) {
        pp.begin_batch();
        if (pp.reserve(7)!=miss) return 15;
        pp.end_batch();
    }
    pp.begin_batch();
    if (pp.find(5)!=miss || pp.find(8)!=miss || pp.reserve(7)!=miss) return 16;
    std::cout << "Ergo expert-cache budget, LRU, protected prefill and deferred publication passed\n";
    return 0;
}
