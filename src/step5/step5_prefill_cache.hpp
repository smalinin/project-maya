#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace step5 {

// Give each layer its own share so a walk through other layers does not
// evict its hot weights. Physical slots can be redistributed at batch boundaries.
class PrefillCacheIndex {
    struct Slot { int physical,expert=-1; };
    struct Layer {
        int base=0, missing=0, previous_end=-1;
        std::vector<Slot> slots;
        std::vector<uint16_t> previous;
        std::vector<uint32_t> trace, heat;
    };
    std::vector<Layer> layers;
    int total=0,next_balance=-1,balances=0;
    bool learn=false;

    void balance() {
        std::vector<std::vector<uint32_t>> priority(layers.size());
        for(size_t i=0;i<layers.size();++i){
            auto& p=priority[i];
            for(uint32_t heat:layers[i].heat)if(heat)p.push_back(heat);
            std::sort(p.begin(),p.end(),std::greater<>{});
        }
        std::vector<int> quotas(layers.size());
        for(int k=0;k<total;++k){
            const auto heat=[&](size_t i) {
                return size_t(quotas[i])<priority[i].size()?priority[i][quotas[i]]:0;
            };
            int best=-1;
            for(int i=0;i<int(layers.size());++i){
                const auto& l=layers[i];
                if(quotas[i]>=l.missing)continue;
                if(best<0){best=i;continue;}
                const bool keep=quotas[i]<int(l.slots.size());
                const bool keep_best=quotas[best]<int(layers[best].slots.size());
                if(heat(i)>heat(best)||(heat(i)==heat(best)&&
                   (keep!=keep_best?keep:int64_t(l.missing)*(quotas[best]+1)>
                                         int64_t(layers[best].missing)*(quotas[i]+1))))best=i;
            }
            if(best<0)break;
            ++quotas[best];
        }
        std::vector<int> vacant;
        for(size_t i=0;i<layers.size();++i){
            auto& l=layers[i];
            if(int(l.slots.size())<=quotas[i])continue;
            // Keep the most frequently repeated existing residents in place.
            const auto heat=[&](const Slot& s){return s.expert<0||l.heat.empty()?0u:l.heat[s.expert];};
            std::stable_sort(l.slots.begin(),l.slots.end(),[&](const Slot& a,const Slot& b){
                if(heat(a)!=heat(b))return heat(a)>heat(b);
                return (a.expert>=0)>(b.expert>=0);
            });
            for(size_t j=quotas[i];j<l.slots.size();++j)vacant.push_back(l.slots[j].physical);
            l.slots.resize(quotas[i]);
        }
        if(vacant.empty())return;
        ++balances;
        for(size_t i=0;i<layers.size();++i)
            while(int(layers[i].slots.size())<quotas[i]){
                layers[i].slots.push_back({vacant.back()});vacant.pop_back();
            }
    }
public:
    struct Access { int slot=-1; bool hit=false; };
    struct Batch {
        std::vector<Access> access;
        int requested=0, adjacent=0;
    };

    void configure(std::span<const int> missing,int capacity) {
        layers.assign(missing.size(),Layer{});total=0;
        for(size_t i=0;i<missing.size();++i)layers[i].missing=missing[i];
        for(int k=0;k<capacity;++k){
            int best=-1;
            for(int i=0;i<int(missing.size());++i)
                if(layers[i].base<missing[i]&&(best<0||int64_t(missing[i])*(layers[best].base+1)>
                                                       int64_t(missing[best])*(layers[i].base+1)))best=i;
            if(best<0)break;
            ++layers[best].base;++total;
        }
        clear();
    }
    int slots() const { return total; }
    int quota(int layer) const { return int(layers[layer].slots.size()); }
    bool holds_layer(int layer) const { return quota(layer)>0; }
    size_t layer_count() const { return layers.size(); }
    int rebalances() const { return balances; }
    const std::vector<uint32_t>& repeats(int layer) const { return layers[layer].trace; }
    void clear(bool adaptive=false) {
        next_balance=-1;balances=0;learn=adaptive&&total>0;
        int physical=0;
        for(auto& l:layers){
            l.slots.clear();
            for(int i=0;i<l.base;++i)l.slots.push_back({physical++});
            l.previous_end=-1;l.previous.clear();l.trace.clear();l.heat.clear();
        }
    }
    void advance(int pos,int chunk) {
        if(!learn)return;
        if(next_balance<0)next_balance=pos+chunk*4;
        if(pos<next_balance)return;
        balance();
        next_balance=pos+chunk*8;
    }

    // A miss may only take a slot whose old weight is not read in this microbatch.
    Batch batch(int layer,int pos,int rows,std::span<const uint16_t> uses,bool enabled,bool trace) {
        auto& l=layers[layer];
        Batch b;
        const bool adjacent=l.previous_end==pos&&l.previous.size()==uses.size();
        const bool allocate=enabled&&!l.slots.empty();
        std::vector<int> free,candidates;
        if(allocate){
            b.access.resize(uses.size());
            for(int j=0;j<int(l.slots.size());++j){
                const auto& slot=l.slots[j];
                if(slot.expert>=0&&uses[slot.expert])b.access[slot.expert]={slot.physical,true};
                else free.push_back(j);
            }
        }
        if(trace&&l.trace.empty())l.trace.resize(uses.size());
        if(learn&&l.heat.empty())l.heat.resize(uses.size());
        for(int e=0;e<int(uses.size());++e)if(uses[e]){
            ++b.requested;
            if(adjacent&&l.previous[e]){
                ++b.adjacent;
                if(trace)++l.trace[e];
                if(learn)++l.heat[e];
            }
            if(allocate&&!free.empty()&&!b.access[e].hit)candidates.push_back(e);
        }
        const size_t count=std::min(free.size(),candidates.size());
        if(count){
            const auto rank=[&](int e){
                const int last=adjacent?l.previous[e]:0;
                return (last?65536:0)+int(uses[e])+last;
            };
            std::partial_sort(candidates.begin(),candidates.begin()+count,candidates.end(),[&](int a,int c){
                const int x=rank(a),y=rank(c);return x==y?a<c:x>y;
            });
            for(size_t i=0;i<count;++i){
                auto& slot=l.slots[free[i]];
                const int id=candidates[i];slot.expert=id;b.access[id]={slot.physical,false};
            }
        }
        l.previous.assign(uses.begin(),uses.end());l.previous_end=pos+rows;
        return b;
    }
};

} // namespace step5
