#include "step5_cache.hpp"
#include "step5_pack.hpp"
#include <iostream>
#include <stdexcept>

int main() {
    static_assert(step5::csa_index_rows(32768,128)==136);
    static_assert(step5::csa_index_rows(4096,3)==16);
    static_assert(step5::csa_index_rows(3,128)==8);
    static_assert(step5::csa_cache_bytes(131072,128)==8527872);
    static_assert(step5::csa_workspace_elements(0,4)==0);
    static_assert(step5::csa_workspace_elements(4105,4)==513*8*4);
    static_assert(step5::csa_workspace_elements(32768,16)==4095*8*16);
    static_assert(step5::csa_workspace_elements(65536,16)==8191*8*16);
    static_assert(step5::csa_workspace_elements(128000,20)<=uint64_t(128000/8)*8*20);

    using namespace step5;
    std::vector<LayerCost> costs(92,{24,8,352});
    for(int i=0;i<3;++i) costs[i]={80,0,0};
    std::vector<DeviceRoom> cards{{48000,2},{48000,2},{48000,2},{48000,2},{48000,2},{24000,1}};
    auto plan=place(costs,cards);
    if(plan.size()!=92)return 1;
    std::vector<int> layers(6);
    auto previous=-1;
    for(size_t i=0;i<plan.size();++i){
        auto [device,count]=plan[i];
        if(device<0||device>=6||device<previous||count<0||count>costs[i].count)return 1;
        cards[device].free-=costs[i].fixed+costs[i].expert*count;
        if(cards[device].free>48000)return 1;
        ++layers[device];previous=device;
    }
    for(int n:layers)if(n==0)return 1;
    std::vector<int> starts;
    for(size_t i=1;i<plan.size();++i)if(plan[i].device!=plan[i-1].device)starts.push_back(int(i));
    std::vector<DeviceRoom> original{{48000,2},{48000,2},{48000,2},{48000,2},{48000,2},{24000,1}};
    auto explicit_same=place(costs,original,starts);
    for(size_t i=0;i<plan.size();++i)
        if(plan[i].device!=explicit_same[i].device||plan[i].residents!=explicit_same[i].residents)return 3;
    auto moved=starts;
    if(moved.back()+1<int(costs.size())){
        ++moved.back();
        auto alternative=place(costs,original,moved);
        if(alternative[moved.back()-1].device!=4||alternative[moved.back()].device!=5)return 4;
        for(size_t i=0;i<alternative.size();++i){
            const auto& p=alternative[i];
            const auto bytes=costs[i].fixed+costs[i].expert*p.residents;
            if(bytes>original[p.device].free)return 5;
            original[p.device].free-=bytes;
        }
    }
    const std::vector<DeviceRoom> two{{1000,1},{1000,1}};
    for(const auto& bad:std::vector<std::vector<int>>{{0},{92},{17,18},{-1}}){
        try {
            place(costs,two,bad);
            return 6;
        }catch(const std::runtime_error&){}
    }
    try {
        place(costs,{{10,1},{100000,1}},{1});
        return 7;
    }catch(const std::runtime_error&){}
    try {
        place(costs,{{0,1},{0,1}});
        return 2;
    } catch (const std::runtime_error&) {}
    std::cout<<"Step-5: six-card memory plan, valid split and insufficient-room rejection passed\n";
}
