#pragma once
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <span>
#include <vector>

namespace step5 {
// Preserve the visit-profile slot order for experts that remain resident. This
// avoids an incidental change to the grouped reduction order for those experts.
inline std::vector<int> resident_experts(std::span<const uint64_t> visits,
                                        std::span<const uint64_t> batches,int keep) {
    std::vector<int> order(visits.size());
    std::iota(order.begin(),order.end(),0);
    std::stable_sort(order.begin(),order.end(),[&](int a,int b){return visits[a]>visits[b];});
    order.resize(keep);
    if(!keep||size_t(keep)==visits.size()||batches.size()!=visits.size())return order;
    const double bsum=std::accumulate(batches.begin(),batches.end(),0.0);
    if(bsum==0)return order;
    const double vsum=std::max(1.0,std::accumulate(visits.begin(),visits.end(),0.0));
    std::vector<double> scores(visits.size());
    std::vector<int> ranked(visits.size());
    std::iota(ranked.begin(),ranked.end(),0);
    for(size_t i=0;i<visits.size();++i)scores[i]=.5*visits[i]/vsum+.5*batches[i]/bsum;
    std::stable_sort(ranked.begin(),ranked.end(),[&](int a,int b){return scores[a]>scores[b];});
    ranked.resize(keep);
    std::vector<bool> wanted(visits.size()),kept(visits.size());
    for(int id:ranked)wanted[id]=true;
    for(int& id:order)if(wanted[id])kept[id]=true;else id=-1;
    auto next=ranked.begin();
    for(int& id:order)if(id<0){while(kept[*next])++next;id=*next++;}
    return order;
}
}
