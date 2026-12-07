#pragma once

#include "ergo_expert_cache.hpp"
#include "ergo_prefill_experts.hpp"

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <string_view>

namespace ergo {

struct SharedFfnConfig {
    int gpu{-1};
    std::vector<int> layers;
    uint64_t workspace(const Pack& p) const {
        if (gpu<0) return 0;
        int widest=p.embd;
        uint64_t bytes=0;
        for (int l : layers) {
            if (size_t(l)>=p.layers.size() || !p.layers[l].router)
                throw std::runtime_error("Ergo shared FFN requires routed MoE layers");
            const auto& t=p.layers[l];
            bytes+=t.up->stored_bytes()+t.down->stored_bytes()+t.shared_norm->stored_bytes();
            widest=std::max(widest,int(t.up->info->shape[1]));
        }
        return bytes+size_t(widest)*(sizeof(float)+sizeof(int8_t))+
               (size_t((widest+31)/32)+size_t(p.embd)*2)*sizeof(float);
    }

    bool owns_requested(size_t device,size_t begin,size_t end) const {
        if (gpu<0 || device!=size_t(gpu)) return false;
        const auto it=std::lower_bound(layers.begin(),layers.end(),int(begin));
        return it!=layers.end() && size_t(*it)<end;
    }

    void validate_routes(const Pack& p,const Placement& layout,int prefill_slots,bool drafting) const {
        if (gpu<0) return;
        if (drafting || !decode_gpu_router_enabled())
            throw std::runtime_error("Ergo remote shared FFN requires GPU routing and generation without DSpark");
        for (int l : layers) {
            const auto& d=layout.devices.at(layout.owner.at(l));
            const int decode_slots=d.cache_slots-prefill_cache_share(d.cache_slots,prefill_slots);
            if (!decode_gpu_layer(p.layers[l],p.top_k,layout.residents[l],decode_slots))
                throw std::runtime_error("Ergo remote shared FFN needs GPU-routed MoE layers on other GPUs");
        }
    }

    static SharedFfnConfig from_env() {
        SharedFfnConfig cfg;
        const auto* value=std::getenv("MAYA_ERGO_TG_SHARED_FFN");
        if (!value || !*value) return cfg;
        const std::string_view text(value);
        auto fail=[] { throw std::runtime_error("MAYA_ERGO_TG_SHARED_FFN needs GPU:LAYER[,LAYER...] (zero based)"); };
        auto number=[&](std::string_view token) {
            int v{};
            const auto [end,error]=std::from_chars(token.data(),token.data()+token.size(),v);
            if (error!=std::errc{} || end!=token.data()+token.size() || v<0) fail();
            return v;
        };
        const auto sep=text.find(':');
        if (sep==text.npos) fail();
        cfg.gpu=number(text.substr(0,sep));
        auto list=text.substr(sep+1);
        while (true) {
            const auto comma=list.find(',');
            cfg.layers.push_back(number(list.substr(0,comma)));
            if (comma==list.npos) break;
            list.remove_prefix(comma+1);
        }
        std::ranges::sort(cfg.layers);
        if (std::adjacent_find(cfg.layers.begin(),cfg.layers.end())!=cfg.layers.end()) fail();
        return cfg;
    }
};

} // namespace ergo
