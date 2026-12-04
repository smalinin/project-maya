#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace step5 {

// A prefill batch scans many layers and experts. One LRU would evict a
// layer's weights before the next microbatch reached it. Give each layer its
// own share and never evict a slot used by the current microbatch.
class PrefillCacheIndex {
    struct Layer {
        int offset=0, previous_end=-1;
        std::vector<int> experts;
        std::vector<uint16_t> previous;
        std::vector<uint32_t> trace;
    };
    std::vector<Layer> layers;
    int total=0;
public:
    struct Access { int slot=-1; bool hit=false; };
    struct Batch {
        std::vector<Access> access;
        int requested=0, adjacent=0;
    };

    void configure(std::span<const int> missing, int capacity) {
        layers.assign(missing.size(),Layer{});total=0;
        std::vector<int> slots(missing.size());
        for(int k=0;k<capacity;++k){
            int best=-1;
            for(int i=0;i<int(missing.size());++i)
                if(slots[i]<missing[i]&&(best<0||int64_t(missing[i])*(slots[best]+1)>
                                               int64_t(missing[best])*(slots[i]+1)))best=i;
            if(best<0)break;
            ++slots[best];
        }
        for(size_t i=0;i<layers.size();++i){
            layers[i].offset=total;total+=slots[i];layers[i].experts.assign(slots[i],-1);
        }
    }
    int slots() const { return total; }
    bool holds_layer(int layer) const { return !layers[layer].experts.empty(); }
    size_t layer_count() const { return layers.size(); }
    const std::vector<uint32_t>& repeats(int layer) const { return layers[layer].trace; }
    void clear() {
        for(auto& l:layers){
            std::fill(l.experts.begin(),l.experts.end(),-1);
            l.previous_end=-1;l.previous.clear();l.trace.clear();
        }
    }

    // `uses` is the routed-row count for each streamed (nonresident) expert.
    // All slots and hits are computed before enqueuing any uploads. A miss may
    // only take a slot whose old weight is not read in this microbatch.
    Batch batch(int layer,int pos,int rows,std::span<const uint16_t> uses,bool enabled,bool trace) {
        auto& l=layers[layer];
        Batch b;
        const bool adjacent=l.previous_end==pos&&l.previous.size()==uses.size();
        const bool allocate=enabled&&!l.experts.empty();
        std::vector<int> free,candidates;
        if(allocate){
            b.access.resize(uses.size());
            for(int j=0;j<int(l.experts.size());++j){
                const int id=l.experts[j];
                if(id>=0&&uses[id])b.access[id]={l.offset+j,true};
                else free.push_back(j);
            }
        }
        if(trace&&l.trace.empty())l.trace.resize(uses.size());
        for(int e=0;e<int(uses.size());++e)if(uses[e]){
            ++b.requested;
            if(adjacent&&l.previous[e]){++b.adjacent;if(trace)++l.trace[e];}
            if(allocate&&!free.empty()&&!b.access[e].hit)candidates.push_back(e);
        }
        const size_t count=std::min(free.size(),candidates.size());
        if(count){
            // Prefer a weight also requested by the preceding microbatch, then
            // frequent routes. Admit only as many candidates as free slots.
            auto rank=[&](int e){
                const int last=adjacent?l.previous[e]:0;
                return (last?65536:0)+int(uses[e])+last;
            };
            std::partial_sort(candidates.begin(),candidates.begin()+count,candidates.end(),[&](int a,int c){
                const int x=rank(a),y=rank(c);return x==y?a<c:x>y;
            });
            for(size_t i=0;i<count;++i){
                const int slot=free[i],id=candidates[i];l.experts[slot]=id;b.access[id]={l.offset+slot,false};
            }
        }
        l.previous.assign(uses.begin(),uses.end());l.previous_end=pos+rows;
        return b;
    }
};

} // namespace step5
