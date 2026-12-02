#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace step5 {

// GPU slots contain immutable weights; identify one by its own model layer
// and expert ID, never by its resident expert slot (which learning can change).
class StageCacheIndex {
    struct Entry { int layer=-1, expert=-1; uint64_t stamp=0; };
    std::vector<Entry> list;
    uint64_t tick=0;
public:
    struct Access { size_t slot; bool hit; };
    void size(size_t n) { list.assign(n,Entry{});tick=0; }
    void clear() { std::fill(list.begin(),list.end(),Entry{});tick=0; }
    size_t slots() const { return list.size(); }
    // Called only for a nonempty index and nonnegative keys.
    Access touch(int layer,int expert) {
        ++tick;
        size_t oldest=0;
        for(size_t i=0;i<list.size();++i){
            auto& e=list[i];
            if(e.layer==layer&&e.expert==expert){e.stamp=tick;return {i,true};}
            if(e.stamp<list[oldest].stamp)oldest=i;
        }
        list[oldest]={layer,expert,tick};
        return {oldest,false};
    }
};

} // namespace step5
