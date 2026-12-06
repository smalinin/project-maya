#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace step5 {

// Match the old sorted sampler's support, ordering and RNG draw. Inspect a
// small sorted prefix first; typical nuclei contain only a few tokens. Fall
// back to the full sorted sum when the prefix cannot prove the same cutoff.
inline int choose_token(std::vector<float>& logits,double temp,int top_k,double top_p,double min_p,
                        std::mt19937_64& rng) {
    for(float& x:logits)if(!std::isfinite(x))x=-INFINITY;
    auto top=std::max_element(logits.begin(),logits.end());
    if(top==logits.end()||!std::isfinite(*top))throw std::runtime_error("nonfinite target logits");
    if(temp==0)return int(top-logits.begin());
    std::vector<int> order(logits.size());
    std::iota(order.begin(),order.end(),0);
    const int k=top_k?std::min(int(order.size()),top_k):int(order.size());
    auto cmp=[&](int a,int b){return logits[a]==logits[b]?a<b:logits[a]>logits[b];};
    auto weight=[&](int i){return std::exp((logits[i]-*top)/temp);};
    auto draw=[&](const std::vector<double>& w,size_t count,double total){
        double u=std::generate_canonical<double,53>(rng)*total;
        for(size_t i=0;i<count;++i)if((u-=w[i])<=0)return order[i];
        return order[0];
    };
    if(k==int(order.size())&&k>64&&top_p<1.){
        double total=0;
        for(int i=0;i<k;++i){const double w=weight(i);if(w>=min_p)total+=w;}
        // Both totals add the same nonnegative weights in different orders.
        // Bound their absolute FP64 rounding difference, including p*total;
        // near a cutoff, redo the sum in the legacy order instead of guessing.
        const double err=8.*std::numeric_limits<double>::epsilon()*k*total;
        const double limit=top_p*total;
        std::vector<double> w;
        double keep=0;
        bool uncertain=false;
        int first=0;
        const int max_prefix=std::min(k,65536);
        for(const int limit_candidates : {64,256,1024,4096,16384,65536}){
            const int last=std::min(k,limit_candidates);
            // The previous sorted prefix remains in place. Select the next
            // candidates from the tail and sort only those candidates.
            if(first==0)std::partial_sort(order.begin(),order.begin()+last,order.end(),cmp);
            else {
                if(last<k)std::nth_element(order.begin()+first,order.begin()+last,order.end(),cmp);
                std::sort(order.begin()+first,order.begin()+last,cmp);
            }
            w.reserve(last);
            for(int i=first;i<last;++i){
                const double x=weight(order[i]);
                if(x<min_p||keep>=limit-err){uncertain=true;break;}
                keep+=x;w.push_back(x);
                if(keep>=limit+err)return draw(w,w.size(),keep);
            }
            if(uncertain||last==k)break;
            // Every remaining weight is at most the last sorted weight.
            if(keep+(max_prefix-last)*w.back()<limit-err)break;
            first=last;
        }
    }
    std::partial_sort(order.begin(),order.begin()+k,order.end(),cmp);
    std::vector<double> w;
    w.reserve(k);
    double sum=0;
    for(int i=0;i<k;++i){
        const double x=weight(order[i]);
        if(x<min_p)break;
        sum+=x;w.push_back(x);
    }
    double keep=0;size_t count=0;
    for(;count<w.size()&&keep<top_p*sum;++count)keep+=w[count];
    return draw(w,count,keep);
}
} // namespace step5
