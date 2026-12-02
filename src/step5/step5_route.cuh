#pragma once
#include "step5_kernels.cuh"
#include <climits>

namespace step5::gpu {
__device__ inline bool stronger(float a,int i,float b,int j) {
    return a>b||(a==b&&i<j);
}

__device__ inline void route_max(float& value,int& id) {
    for(int s=16;s;s>>=1){
        const auto v=__shfl_xor_sync(0xffffffff,value,s);
        const auto i=__shfl_xor_sync(0xffffffff,id,s);
        if(stronger(v,i,value,id)){value=v;id=i;}
    }
}

// One CTA per token. Bias affects the sort, not the mixture weights. Resolve
// ties by expert ID and sum sigmoid weights in the same order as the host.
__global__ void select_experts(const float* logits,const float* bias,int experts,float scale,
                               bool normalize,int* picks,float* weights) {
    const int t=threadIdx.x, row=blockIdx.x, lane=t%32, warp=t/32;
    __shared__ float prob[1024],score[1024],maximum[8];
    __shared__ int index[8],chosen[8];
    for(int i=t;i<experts;i+=256){
        const float q=1.f/(1.f+expf(-logits[size_t(row)*experts+i]));
        const float s=q+(bias?bias[i]:0.f);
        prob[i]=q;score[i]=isnan(s)?-CUDART_INF_F:s;
    }
    __syncthreads();
    for(int k=0;k<8;++k){
        float v=-CUDART_INF_F;int id=INT_MAX;
        for(int i=t;i<experts;i+=256)if(stronger(score[i],i,v,id)){v=score[i];id=i;}
        route_max(v,id);
        if(!lane){maximum[warp]=v;index[warp]=id;}
        __syncthreads();
        if(t==0){
            v=maximum[0];id=index[0];
            for(int j=1;j<8;++j)if(stronger(maximum[j],index[j],v,id)){v=maximum[j];id=index[j];}
            chosen[k]=id;score[id]=CUDART_NAN_F;
        }
        __syncthreads();
    }
    if(t==0){
        float sum=0;
        for(int id:chosen)sum+=prob[id];
        const float denom=normalize?fmaxf(sum,.00006103515625f):1.f;
        for(int j=0;j<8;++j){
            picks[row*8+j]=chosen[j];
            weights[row*8+j]=scale*prob[chosen[j]]/denom;
        }
    }
}

// Map the selected (row, expert) pairs to the grouped IQ descriptors. Expert
// groups are sorted in cache-slot order, as in the original host path. There
// are at most 32 entries, so warp shuffles suffice even with repeated picks.
__global__ void group_resident(const int* picks,const float* picked_w,const int* slots,
                              const uint8_t* pool,size_t stride,int entries,
                              unsigned long long* ptr,int* bounds,int* order,int* groups,
                              int* map,float* weight) {
    const int t=threadIdx.x, row=t/8;
    const bool active=t<entries;
    const int slot=active?slots[picks[t]]:INT_MAX;
    int before=0,earlier=0,in_row=0;
    for(int j=0;j<entries;++j){
        const auto s=__shfl_sync(0xffffffff,slot,j);
        before+=s<slot;
        earlier+=(s==slot&&j<t);
        in_row+=(s<slot&&j/8==row);
    }
    const auto leaders=__ballot_sync(0xffffffff,active&&earlier==0);
    int ordinal=0;
    for(unsigned remain=leaders;remain;remain&=remain-1)
        ordinal+=__shfl_sync(0xffffffff,slot,__ffs(remain)-1)<slot;
    if(active){
        const int entry=row*8+in_row;
        order[before+earlier]=entry;
        weight[entry]=picked_w[t];
        map[entry]=entry;
        if(!earlier){
            ptr[ordinal]=reinterpret_cast<unsigned long long>(pool+size_t(slot)*stride);
            bounds[ordinal]=before;
        }
    }
    if(t==0){
        *groups=__popc(leaders);
        bounds[__popc(leaders)]=entries;
    }
}
}
