#pragma once
#include <array>
#include <chrono>
#include <cmath>

namespace step5 {
enum class MissMode { cpu, gpu, automatic };

inline constexpr int kMissBands=7;

struct MissTune {
    struct Rate {
        double us_per_row=0;
        int samples=0;
        void note(double us,int entries) {
            if(entries<=0||!std::isfinite(us)||us<=0)return;
            const double rate=us/entries;
            us_per_row=samples?.75*us_per_row+.25*rate:rate;
            if(samples<2)++samples;
        }
    };
    Rate cpu,gpu;
    unsigned choices=0;
    bool use_gpu() {
        if(cpu.samples<2)return false;
        if(gpu.samples<2)return true;
        const bool faster=gpu.us_per_row<.90*cpu.us_per_row;
        // Refresh the other rate occasionally without a startup benchmark.
        return (++choices%64)==0?!faster:faster;
    }
};

// Separate generation and speculative verification from prompt batches.
// A single miss and several misses have different CPU parallelism/PCIe costs.
inline int miss_band(int rows,int entries,int experts) {
    if(entries<1||experts<1)return -1;
    if(rows<=4)return (rows==1?3:5)+(entries>1);
    if(rows<8||entries<4||entries*2<experts*3)return -1;
    return entries<experts*3?0:entries<experts*6?1:2;
}
}
