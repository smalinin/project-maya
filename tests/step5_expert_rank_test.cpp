#include "step5_expert_rank.hpp"
#include <array>
#include <iostream>

int main() {
    using step5::resident_experts;
    const std::array<uint64_t,5> visits{6,4,0,9,1}, batches{2,24,90,2,2}, unused{};
    if(resident_experts(visits,{},3)!=std::vector<int>{3,0,1})return 1;
    if(resident_experts(visits,unused,3)!=std::vector<int>{3,0,1})return 2;
    if(resident_experts(visits,batches,3)!=std::vector<int>{3,2,1})return 3;
    if(resident_experts(visits,batches,5)!=std::vector<int>{3,0,1,4,2})return 4;
    if(!resident_experts(visits,batches,0).empty())return 5;
    if(resident_experts(unused,batches,3)!=std::vector<int>{0,1,2})return 6;
    constexpr std::array<uint64_t,3> tied{UINT64_MAX,UINT64_MAX,UINT64_MAX};
    if(resident_experts(tied,tied,2)!=std::vector<int>{0,1})return 7;
    std::cout<<"Step-5 batch ranking preserves the slot budget and common expert slots\n";
}
