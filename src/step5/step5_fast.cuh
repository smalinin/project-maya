#pragma once
#include "step5_kernels.cuh"
#include <mma.h>

namespace step5::gpu {
namespace tc = nvcuda::wmma;

// Each warp handles one query and 16 region summaries. It writes four
// provider scores directly, without spilling the 16 per-head dot products.
__global__ void fused_scores(const __half* queries,const float* weights,const __half* summaries,
                             float* scores,int nr,int n,int first) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int D=16,W=4;
    __shared__ __align__(32) __half tail[D*ix_dim];
    __shared__ __align__(32) float products[W][D*D];
    const int t=threadIdx.x, warp=t/32, lane=t%32;
    const int r0=blockIdx.x*D,qi=blockIdx.y*W+warp;
    const __half* matrix=summaries+size_t(r0)*ix_dim;
    if(r0+D>nr){
        for(int i=t;i<D*ix_dim;i+=W*32)
            tail[i]=r0+i/ix_dim<nr?matrix[i]:__float2half(0);
        __syncthreads();
        matrix=tail;
    }
    if(qi>=n)return;
    const __half* q=queries+size_t(qi)*ix_heads*ix_dim;
    tc::fragment<tc::matrix_a,D,D,D,__half,tc::row_major> a;
    tc::fragment<tc::matrix_b,D,D,D,__half,tc::col_major> b;
    tc::fragment<tc::accumulator,D,D,D,float> c;
    tc::fill_fragment(c,0.f);
    for(int k=0;k<ix_dim;k+=D){
        tc::load_matrix_sync(a,matrix+k,ix_dim);
        tc::load_matrix_sync(b,q+k,ix_dim);
        tc::mma_sync(c,a,b,c);
    }
    tc::store_matrix_sync(products[warp],c,D,tc::mem_row_major);
    __syncwarp();
    for(int i=lane;i<D*providers;i+=32){
        const int r=r0+i/providers,provider=i%providers;
        if(r>=nr)continue;
        float score=-CUDART_INF_F;
        if(csa_visible(summaries,r,first+qi)){
            score=0.f;
#pragma unroll
            for(int h=0;h<4;++h)
                score+=csa_head_score(products[warp][(i/providers)*D+provider*4+h],
                                      weights[qi*ix_heads+provider*4+h]);
        }
        scores[(size_t(qi)*providers+provider)*nr+r]=score;
    }
#endif
}

constexpr int indexed_tile = 128;
constexpr int indexed_tiles_max = (selected+indexed_tile-1)/indexed_tile;
constexpr int indexed_dim = 192, indexed_heads=16;
constexpr int indexed_raw_words = indexed_dim / 32 * 34 / 4;

struct alignas(32) IndexedScratch {
    __half q[indexed_heads*indexed_dim];
    __half kv[indexed_heads*indexed_dim];
    uint32_t raw[2][2][indexed_heads*indexed_raw_words];
    float sum_value[indexed_heads*indexed_dim];
    float product[4][indexed_heads*indexed_heads];
    __half probabilities[indexed_heads*indexed_heads];
    int row[2][indexed_heads];
    float maximum[indexed_heads], denominator[indexed_heads], scale[indexed_heads];
};
static_assert(sizeof(IndexedScratch)<48*1024);

__device__ inline void async_word(uint32_t* dst,const uint32_t* src,bool valid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const auto sh=static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
                 :: "r"(sh), "l"(src), "r"(valid?4:0) : "memory");
#endif
}

template<bool Q8>
__device__ inline void stage_indexed(IndexedScratch& s,int bank,int begin,int end,int lo,int pos,
                       int kv,int n_kv,int slots,const int* ids,const uint8_t* k,const uint8_t* v) {
    const int t=threadIdx.x;
    if(t<indexed_heads){
        const int i=begin+t;
        const int at=i<end?(ids?ids[i]:lo+i):-1;
        s.row[bank][t]=at>=0 && at<=pos?(at%slots)*n_kv+kv:-1;
    }
    __syncthreads();
    if constexpr(Q8){
        const auto* K=reinterpret_cast<const uint32_t*>(k);
        const auto* V=reinterpret_cast<const uint32_t*>(v);
        for(int i=t;i<indexed_heads*indexed_raw_words;i+=128){
            const int row=s.row[bank][i/indexed_raw_words], col=i%indexed_raw_words;
            async_word(s.raw[bank][0]+i,K+size_t(max(row,0))*indexed_raw_words+col,row>=0);
            async_word(s.raw[bank][1]+i,V+size_t(max(row,0))*indexed_raw_words+col,row>=0);
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("cp.async.commit_group;" ::: "memory");
#endif
    }
}

template<bool Q8>
__device__ inline void expand_indexed(IndexedScratch& s,int bank,int which,const uint8_t* cache) {
    const auto* packed=reinterpret_cast<const uint8_t*>(s.raw[bank][which]);
    for(int i=threadIdx.x;i<indexed_heads*indexed_dim;i+=128){
        const int row=i/indexed_dim, col=i%indexed_dim;
        if constexpr(Q8) s.kv[i]=__float2half(read_kv(packed+row*204,col,true));
        else {
            const int at=s.row[bank][row];
            s.kv[i]=at>=0?reinterpret_cast<const __half*>(cache)[size_t(at)*indexed_dim+col]:__float2half(0);
        }
    }
}

// One block handles a physical KV provider and 16 query heads, one 128-key
// slice. QK and PV use FP16 inputs and FP32 tensor-core accumulation. Only
// indexed rows are staged; no dequantized cache is kept in global memory.
template<bool Q8>
__global__ void indexed_attention(const float* q,const uint8_t* k,const uint8_t* v,const int* ids,
                   float* partial,float* stats,int start,int heads,int kv_heads,
                   int slots,int window,int tiles) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int D=indexed_heads, E=indexed_dim;
    __shared__ IndexedScratch s;
    const int t=threadIdx.x,warp=t/32,lane=t%32;
    const int kv=blockIdx.x,ti=blockIdx.y,row=blockIdx.z,pos=start+row;
    const int h0=kv*D,lo=window?max(0,pos-window+1):0,hi=ids?selected:pos-lo+1;
    const int end=min((ti+1)*indexed_tile,hi);
    const int* sel=ids?ids+(size_t(row)*providers+kv)*selected:nullptr;
    q+=(size_t(row)*heads+h0)*E;
    for(int i=t;i<D*E;i+=128){s.q[i]=__float2half(q[i]);s.sum_value[i]=0.f;}
    if(t<D){s.maximum[t]=-CUDART_INF_F;s.denominator[t]=0.f;}
    int first=ti*indexed_tile,bank=0;
    if(first<end)stage_indexed<Q8>(s,bank,first,end,lo,pos,kv,kv_heads,slots,sel,k,v);
    for(int base=first;base<end;base+=D,bank^=1){
        if constexpr(Q8) asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        expand_indexed<Q8>(s,bank,0,k);
        // Keep one upcoming compressed tile in flight while computing QK and PV.
        if(base+D<end)stage_indexed<Q8>(s,bank^1,base+D,end,lo,pos,kv,kv_heads,slots,sel,k,v);
        __syncthreads();
        if(warp==0){
            tc::fragment<tc::matrix_a,D,D,D,__half,tc::row_major> a;
            tc::fragment<tc::matrix_b,D,D,D,__half,tc::col_major> b;
            tc::fragment<tc::accumulator,D,D,D,float> c;
            tc::fill_fragment(c,0.f);
#pragma unroll
            for(int d=0;d<E;d+=D){
                tc::load_matrix_sync(a,s.q+d,E);
                tc::load_matrix_sync(b,s.kv+d,E);
                tc::mma_sync(c,a,b,c);
            }
            tc::store_matrix_sync(s.product[0],c,D,tc::mem_row_major);
        }
        __syncthreads();
        if(t<D){
            float next=s.maximum[t],p[D];
#pragma unroll
            for(int j=0;j<D;++j){
                p[j]=s.row[bank][j]>=0?s.product[0][t*D+j]*.07216878365f:-CUDART_INF_F;
                next=fmaxf(next,p[j]);
            }
            float old=s.denominator[t]>0.f?expf(s.maximum[t]-next):0.f;
            float total=s.denominator[t]*old;
#pragma unroll
            for(int j=0;j<D;++j){
                const float v0=s.row[bank][j]>=0?expf(p[j]-next):0.f;
                total+=v0;
                s.probabilities[t*D+j]=__float2half(v0);
            }
            s.maximum[t]=next;s.denominator[t]=total;s.scale[t]=old;
        }
        expand_indexed<Q8>(s,bank,1,v);
        __syncthreads();
        tc::fragment<tc::matrix_a,D,D,D,__half,tc::row_major> p;
        tc::load_matrix_sync(p,s.probabilities,D);
        for(int d=warp*D;d<E;d+=4*D){
            tc::fragment<tc::matrix_b,D,D,D,__half,tc::row_major> b;
            tc::fragment<tc::accumulator,D,D,D,float> c;
            tc::fill_fragment(c,0.f);
            tc::load_matrix_sync(b,s.kv+d,E);
            tc::mma_sync(c,p,b,c);
            tc::store_matrix_sync(s.product[warp],c,D,tc::mem_row_major);
            __syncwarp();
            for(int i=lane;i<D*D;i+=32){
                const int h=i/D,col=d+i%D;
                auto& z=s.sum_value[h*E+col];
                z=z*s.scale[h]+s.product[warp][i];
            }
            __syncwarp();
        }
        __syncthreads();
    }
    for(int i=t;i<D*E;i+=128){
        const size_t group=(size_t(row)*heads+h0+i/E)*tiles+ti;
        partial[group*E+i%E]=s.sum_value[i];
    }
    if(t<D){
        const size_t group=(size_t(row)*heads+h0+t)*tiles+ti;
        stats[2*group]=s.maximum[t];
        stats[2*group+1]=s.denominator[t];
    }
#endif
}
}
