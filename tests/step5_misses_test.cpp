#include "step5_misses.hpp"
#include <iostream>

int main() {
    using namespace step5;
    if(miss_band(128,10,10)!=-1||miss_band(128,3,1)!=-1||miss_band(128,8,4)!=0||
       miss_band(128,16,4)!=1||miss_band(128,24,4)!=2||miss_band(1,1,1)!=3||
       miss_band(1,2,2)!=4||miss_band(4,1,1)!=5||miss_band(4,8,2)!=6||miss_band(1,0,0)!=-1)return 1;
    MissTune t;
    if(t.use_gpu())return 2;
    t.cpu.note(400,4);t.cpu.note(900,9);
    if(!t.use_gpu())return 3;
    t.gpu.note(440,4);t.gpu.note(880,8);
    if(t.use_gpu())return 4;
    for(int i=0;i<8;++i)t.cpu.note(1200,4);
    if(!t.use_gpu())return 5;
    for(int i=0;i<61;++i)if(!t.use_gpu())return 6;
    if(t.use_gpu()||!t.use_gpu())return 7;  // sample CPU once, then resume GPU
    std::cout<<"Step-5 missed-expert calibration and conservative reuse threshold passed\n";
}
