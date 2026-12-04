#pragma once
#include "step5_kernels.cuh"
#include <mma.h>
#include <type_traits>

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

constexpr int indexed_heads = 16, indexed_dim = 192;
constexpr int indexed_tile = 128;
constexpr int indexed_warps = 2, indexed_key_step = indexed_warps*16;
constexpr int indexed_raw_words = indexed_dim / 32 * 34 / 4;
constexpr float indexed_softmax_offset = 3.f*.6931f;
constexpr float indexed_softmax_ftz = -20.f;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template<bool Packed>
struct alignas(32) IndexedScratch {
    __half2 q[Packed?1:indexed_heads*indexed_dim/2];
    // K and V are staged in turn. Reuse the same storage for the final half outputs.
    __half2 kv[indexed_warps][indexed_heads*indexed_dim/2];
    uint32_t raw[indexed_warps][indexed_heads*indexed_raw_words];
    int slot[indexed_warps][16];
    float max_score[indexed_warps][indexed_heads], rowsum[indexed_warps][indexed_heads];
};
static_assert(sizeof(IndexedScratch<false>)<48*1024);

__device__ inline uint32_t indexed_bits(__half2 value) {
    return uint32_t(__half_as_ushort(__low2half(value))) | uint32_t(__half_as_ushort(__high2half(value)))<<16;
}
__device__ inline __half2 indexed_half2(uint32_t bits) {
    return __halves2half2(__ushort_as_half(uint16_t(bits)),__ushort_as_half(uint16_t(bits>>16)));
}

// A and B register order for m16n8k16.row.col. The FP16 pairs of B are
// arranged as [output column][key], for both QK and PV.
__device__ inline void indexed_mma_qk(float (&acc)[4],const uint32_t (&a)[4],uint32_t b0,uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3])
        : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));
}
__device__ inline void indexed_mma_pv(uint32_t (&acc)[2],const uint32_t (&a)[4],uint32_t b0,uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
        : "+r"(acc[0]),"+r"(acc[1]) : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));
}

template<bool Packed>
__device__ inline void indexed_prefetch_q8(IndexedScratch<Packed>& s,int warp,int lane,const uint8_t* cache) {
    const auto* src=reinterpret_cast<const uint32_t*>(cache);
    for(int i=lane;i<16*indexed_raw_words;i+=32){
        const int row=s.slot[warp][i/indexed_raw_words],col=i%indexed_raw_words;
        const auto dest=static_cast<uint32_t>(__cvta_generic_to_shared(s.raw[warp]+i));
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
                     :: "r"(dest),"l"(src+size_t(max(row,0))*indexed_raw_words+col),"r"(row>=0?4:0):"memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template<bool Q8,bool Packed>
__device__ inline void indexed_load(IndexedScratch<Packed>& s,int warp,int lane,const uint8_t* cache) {
    constexpr int stride=indexed_dim/2;
    if constexpr(Q8){
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncwarp();
    }
    for(int i=lane;i<16*stride;i+=32){
        const int key=i/stride,col=i%stride;
        if constexpr(Q8){
            const auto* row=reinterpret_cast<const uint8_t*>(s.raw[warp])+key*204;
            s.kv[warp][i]=__floats2half2_rn(read_kv(row,2*col,true),read_kv(row,2*col+1,true));
        }else{
            const int row=s.slot[warp][key];
            s.kv[warp][i]=row<0?__floats2half2_rn(0,0):reinterpret_cast<const __half2*>(cache)[size_t(row)*stride+col];
        }
    }
    __syncwarp();
}
#endif

// Pack the scaled query fragments once, instead of once for each of the 33
// selected-key tiles. Lane-contiguous words are shared by both warps via L1.
__global__ void prepare_indexed_queries(const float* q,uint32_t* packed,size_t words) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int stride=indexed_dim/2;
    constexpr int per_group=indexed_heads*stride;
    const size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=words)return;
    const int lane=i%32,fragment=(i/32)%4,c=(i/128)%(stride/8);
    const int head=lane/4+8*(fragment%2),col=8*c+lane%4+4*(fragment/2);
    const float2 pair=reinterpret_cast<const float2*>(q)[(i/per_group)*per_group+head*stride+col];
    const __half2 scale=__float2half2_rn(.07216878365f);
    packed[i]=indexed_bits(__hmul2(__floats2half2_rn(pair.x,pair.y),scale));
#endif
}

__device__ inline unsigned long long csa_hash_word(unsigned long long x) {
    x=(x^(x>>30))*0xbf58476d1ce4e5b9ull;
    x=(x^(x>>27))*0x94d049bb133111ebull;
    return x^(x>>31);
}
// Each term includes the layer, absolute query, provider and physical row
// position. XOR allows independent groups to complete in any order.
__global__ void hash_selected_rows(const int* ids,unsigned long long* digest,int pos,int layer) {
    const int group=blockIdx.x;
    const unsigned long long seed=(static_cast<unsigned long long>(layer)<<40)|
        (static_cast<unsigned long long>(pos+group/providers)<<2)|(group%providers);
    const auto* rows=ids+size_t(group)*selected;
    unsigned long long h=0;
    for(int i=threadIdx.x;i<selected;i+=blockDim.x)
        h^=csa_hash_word(csa_hash_word(seed)^(static_cast<unsigned long long>(i)<<32)^uint32_t(rows[i]));
    for(int j=16;j;j>>=1)h^=__shfl_xor_sync(0xffffffff,h,j);
    if(!(threadIdx.x%32))atomicXor(digest,h);
}

// Step-5's 192-wide GQA16 sparse MMA numerical layout follows llama.cpp's
// fattn-mma-f16: FP16 query scaling, FP32 QK, two warps over 32 keys, and
// FP16 PV with a shifted softmax maximum. CTA splits are merged in FP32.
// This consumes the provider's selected original K/V rows, never dense/SWA.
template<bool Q8,int Tile=indexed_tile,bool Packed=false>
__global__ void indexed_attention(const std::conditional_t<Packed,uint32_t,float>* q,
                   const uint8_t* k,const uint8_t* v,const int* ids,
                   float* partial,float* stats,int start,int slots,int tiles) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(Tile%indexed_key_step==0);
    constexpr int stride=indexed_dim/2;
    __shared__ IndexedScratch<Packed> s;
    const int t=threadIdx.x,warp=t/32,lane=t%32,h=lane/4,j=lane%4;
    const int provider=blockIdx.x,ti=blockIdx.y,row=blockIdx.z,pos=start+row;
    const int* selected_ids=ids+(size_t(row)*providers+provider)*selected;
    uint32_t queries[stride/8][4];
    if constexpr(Packed){
        q+=(size_t(row)*providers+provider)*indexed_heads*stride+lane;
#pragma unroll
        for(int c=0;c<stride/8;++c)
#pragma unroll
            for(int f=0;f<4;++f)queries[c][f]=q[c*128+f*32];
    }else{
        q+=(size_t(row)*providers+provider)*indexed_heads*indexed_dim;
        const __half2 scale=__float2half2_rn(.07216878365f);
        for(int i=t;i<indexed_heads*stride;i+=indexed_warps*32){
            const float2 pair=reinterpret_cast<const float2*>(q)[i];
            s.q[i]=__hmul2(__floats2half2_rn(pair.x,pair.y),scale);
        }
        __syncthreads();
#pragma unroll
        for(int c=0;c<stride/8;++c){
            const int col=8*c+j;
            queries[c][0]=indexed_bits(s.q[h*stride+col]);
            queries[c][1]=indexed_bits(s.q[(h+8)*stride+col]);
            queries[c][2]=indexed_bits(s.q[h*stride+col+4]);
            queries[c][3]=indexed_bits(s.q[(h+8)*stride+col+4]);
        }
    }

    uint32_t values[indexed_dim/8][2]={};
    float maximum[2]={-CUDART_INF_F,-CUDART_INF_F},sum[2]={};
    const int first=ti*Tile, end=min(first+Tile,selected);
    for(int base=first+warp*16;base<end;base+=indexed_key_step){
        if(lane<16){
            const int at=base+lane<end?selected_ids[base+lane]:-1;
            s.slot[warp][lane]=(at>=0 && at<=pos && at<slots)?at*providers+provider:-1;
        }
        __syncwarp();
        // An empty half tile contributes neither weights nor values.
        if(!__any_sync(0xffffffff,lane<16 && s.slot[warp][lane]>=0))continue;
        if constexpr(Q8)indexed_prefetch_q8(s,warp,lane,k);
        indexed_load<Q8,Packed>(s,warp,lane,k);
        if constexpr(Q8)indexed_prefetch_q8(s,warp,lane,v);

        float scores[2][4]={};
#pragma unroll
        for(int c=0;c<stride/8;++c){
            const auto* x=s.kv[warp]+8*c+j;
            indexed_mma_qk(scores[0],queries[c],indexed_bits(x[h*stride]),indexed_bits(x[h*stride+4]));
            indexed_mma_qk(scores[1],queries[c],indexed_bits(x[(h+8)*stride]),indexed_bits(x[(h+8)*stride+4]));
        }

        uint32_t probabilities[4];
        __half2 rescale[2];
#pragma unroll
        for(int group=0;group<2;++group){
            const int c=2*group;
            float next=maximum[group];
#pragma unroll
            for(int part=0;part<2;++part){
                if(s.slot[warp][8*part+2*j]<0)scores[part][c]=-CUDART_INF_F;
                if(s.slot[warp][8*part+2*j+1]<0)scores[part][c+1]=-CUDART_INF_F;
                next=fmaxf(next,scores[part][c]+indexed_softmax_offset);
                next=fmaxf(next,scores[part][c+1]+indexed_softmax_offset);
            }
            next=fmaxf(next,__shfl_xor_sync(0xffffffff,next,2));
            next=fmaxf(next,__shfl_xor_sync(0xffffffff,next,1));
            const float diff=maximum[group]-next;
            const float old=diff>=indexed_softmax_ftz?expf(diff):0.f;
            maximum[group]=next;
            float add=0.f;
#pragma unroll
            for(int part=0;part<2;++part){
                const float p0=expf(scores[part][c]-next),p1=expf(scores[part][c+1]-next);
                add+=p0;add+=p1;
                probabilities[2*part+group]=indexed_bits(__floats2half2_rn(p0,p1));
            }
            sum[group]=old*sum[group]+add;
            rescale[group]=__float2half2_rn(old);
        }
        // The entire warp finished reading K before the shared tile becomes V.
        __syncwarp();
        indexed_load<Q8,Packed>(s,warp,lane,v);
        const auto* x=reinterpret_cast<const __half*>(s.kv[warp]);
#pragma unroll
        for(int d=0;d<indexed_dim/8;++d){
            const int col=d*8+h;
            const int r=2*j*indexed_dim+col;
            values[d][0]=indexed_bits(__hmul2(indexed_half2(values[d][0]),rescale[0]));
            values[d][1]=indexed_bits(__hmul2(indexed_half2(values[d][1]),rescale[1]));
            const uint32_t v0=indexed_bits(__halves2half2(x[r],x[r+indexed_dim]));
            const uint32_t v1=indexed_bits(__halves2half2(x[r+8*indexed_dim],x[r+9*indexed_dim]));
            indexed_mma_pv(values[d],probabilities,v0,v1);
        }
        __syncwarp();
    }
#pragma unroll
    for(int group=0;group<2;++group){
        float den=sum[group];
        den+=__shfl_xor_sync(0xffffffff,den,2);
        den+=__shfl_xor_sync(0xffffffff,den,1);
        const int head=h+8*group;
        if(j==0){s.max_score[warp][head]=maximum[group];s.rowsum[warp][head]=den;}
#pragma unroll
        for(int d=0;d<indexed_dim/8;++d)s.kv[warp][head*stride+4*d+j]=indexed_half2(values[d][group]);
    }
    __syncthreads();
    if constexpr(Packed){
        // Use the two warp-combination weights once per head instead of
        // evaluating them for every pair of columns.
        if(t<indexed_heads){
            const float m=fmaxf(s.max_score[0][t],s.max_score[1][t]);
            const float w0=s.rowsum[0][t]>0?expf(s.max_score[0][t]-m):0.f;
            const float w1=s.rowsum[1][t]>0?expf(s.max_score[1][t]-m):0.f;
            const size_t group=((size_t(row)*providers+provider)*indexed_heads+t)*tiles+ti;
            stats[2*group]=m;stats[2*group+1]=s.rowsum[0][t]*w0+s.rowsum[1][t]*w1;
            s.max_score[0][t]=w0;s.max_score[1][t]=w1;
        }
        __syncthreads();
    }
    for(int i=t;i<indexed_heads*stride;i+=indexed_warps*32){
        const int h0=i/stride;
        const size_t group=((size_t(row)*providers+provider)*indexed_heads+h0)*tiles+ti;
        float w0,w1;
        if constexpr(Packed){
            w0=s.max_score[0][h0];w1=s.max_score[1][h0];
        }else{
            const float m=fmaxf(s.max_score[0][h0],s.max_score[1][h0]);
            w0=s.rowsum[0][h0]>0?expf(s.max_score[0][h0]-m):0.f;
            w1=s.rowsum[1][h0]>0?expf(s.max_score[1][h0]-m):0.f;
            if(i%stride==0){stats[2*group]=m;stats[2*group+1]=s.rowsum[0][h0]*w0+s.rowsum[1][h0]*w1;}
        }
        const float2 a=__half22float2(s.kv[0][i]),b=__half22float2(s.kv[1][i]);
        reinterpret_cast<float2*>(partial)[group*stride+i%stride]=make_float2(a.x*w0+b.x*w1,a.y*w0+b.y*w1);
    }

#endif
}
}
