#include "ergo_expert_cache.hpp"

#include <iostream>

int main() {
    using ergo::ExpertCache;
    using ergo::fit_expert_cache;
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
    std::cout << "Ergo expert-cache budget, LRU and deferred publication passed\n";
    return 0;
}
