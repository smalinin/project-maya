#pragma once

#include "ergo_prefill_attention.hpp"
#include <cuda_fp16.h>
#include <math_constants.h>
#include <mma.h>

namespace ergo::prefill {
namespace detail {
constexpr int H = prefill_attention_head_dim, R = 16;
namespace wmma = nvcuda::wmma;

// Inkling 2's tiled prompt attention pattern (QK/PV on tensor cores, online
// softmax per split, F32 merge), reduced to causal global GQA. The prefix
// and the uncommitted current batch have distinct F16 K/V storage in Ergo.
// This adapter uses WMMA rather than Inkling's architecture-specific fragments.
__global__ void flash_tile(const float* q, const __half* prefix_k, const __half* prefix_v,
                           const __half* pending_k, const __half* pending_v, int pending_begin, int begin, int rows,
                           int heads, int kv_heads, int split_keys, float* parts) {
#if __CUDA_ARCH__ >= 800
    const int lane = threadIdx.x, head = blockIdx.y, split = blockIdx.x;
    const int row0 = blockIdx.z*R, first = split*split_keys;
    const int end = min(first+split_keys,begin+min(rows,row0+R));
    const int kh = head/(heads/kv_heads);
    __shared__ __align__(32) __half qh[R*H], ql[R*H], k[R*H], v[R*H];
    __shared__ __align__(32) __half ph[R*R], pl[R*R];
    __shared__ __align__(32) float tile[R*R], rescale[R];
    float acc[H/R][R*R/32]{};
    float m=-CUDART_INF_F, sum=0.f; // lanes 0..15 own the softmax rows
    for (int i=lane; i<R*H; i+=32) {
        const int row=row0+i/H;
        const float x=row<rows ? q[(size_t(row)*heads+head)*H+i%H] : 0.f;
        const __half h=__float2half_rn(x);
        qh[i]=h;
        ql[i]=__float2half_rn(x-__half2float(h));
    }
    __syncwarp();
    for (int key=first; key<end; key+=R) {
        for (int i=lane; i<R*H; i+=32) {
            const int pos=key+i/H;
            const bool pending=pos>=pending_begin;
            if (pos>=end) { k[i]=__float2half_rn(0.f); v[i]=__float2half_rn(0.f); continue; }
            const size_t cell=(size_t(pending ? pos-pending_begin : pos)*kv_heads+kh)*H+i%H;
            k[i]=(pending ? pending_k : prefix_k)[cell];
            v[i]=(pending ? pending_v : prefix_v)[cell];
        }
        __syncwarp();
        wmma::fragment<wmma::matrix_a,R,R,R,__half,wmma::row_major> fa;
        wmma::fragment<wmma::matrix_b,R,R,R,__half,wmma::col_major> fk;
        wmma::fragment<wmma::accumulator,R,R,R,float> fc;
        wmma::fill_fragment(fc,0.f);
        #pragma unroll
        for (int c=0; c<H; c+=R) {
            wmma::load_matrix_sync(fa,qh+c,H);
            wmma::load_matrix_sync(fk,k+c,H);
            wmma::mma_sync(fc,fa,fk,fc);
            wmma::load_matrix_sync(fa,ql+c,H);
            wmma::mma_sync(fc,fa,fk,fc);
        }
        wmma::store_matrix_sync(tile,fc,R,wmma::mem_row_major);
        __syncwarp();
        if (lane<R) {
            const int row=row0+lane;
            const int count=row<rows ? min(R,min(end,begin+row+1)-key) : 0;
            constexpr float scale=0.08838834764831845f; // 1 / sqrt(128)
            float next=m;
            for (int j=0; j<count; ++j) next=fmaxf(next,tile[lane*R+j]*scale);
            const float alpha=sum>0.f ? expf(m-next) : 0.f;
            float add=0.f;
            for (int j=0; j<R; ++j) {
                const float p=j<count ? expf(tile[lane*R+j]*scale-next) : 0.f;
                const __half h=__float2half_rn(p);
                ph[lane*R+j]=h;
                pl[lane*R+j]=__float2half_rn(p-__half2float(h));
                add+=p;
            }
            rescale[lane]=alpha;
            m=next;
            sum=sum*alpha+add;
        }
        __syncwarp();
        wmma::fragment<wmma::matrix_a,R,R,R,__half,wmma::row_major> fp, fr;
        wmma::fragment<wmma::matrix_b,R,R,R,__half,wmma::row_major> fv;
        wmma::load_matrix_sync(fp,ph,R);
        wmma::load_matrix_sync(fr,pl,R);
        #pragma unroll
        for (int c=0; c<H/R; ++c) {
            wmma::fill_fragment(fc,0.f);
            wmma::load_matrix_sync(fv,v+c*R,H);
            wmma::mma_sync(fc,fp,fv,fc);
            wmma::mma_sync(fc,fr,fv,fc);
            wmma::store_matrix_sync(tile,fc,R,wmma::mem_row_major);
            __syncwarp();
            #pragma unroll
            for (int j=0; j<R*R/32; ++j) {
                const int i=lane+j*32;
                acc[c][j]=fmaf(acc[c][j],rescale[i/R],tile[i]);
            }
            __syncwarp();
        }
    }
    #pragma unroll
    for (int c=0; c<H/R; ++c) {
        #pragma unroll
        for (int j=0; j<R*R/32; ++j) {
            const int i=lane+j*32, row=row0+i/R;
            if (row<rows) parts[((size_t(row)*heads+head)*gridDim.x+split)*(H+2)+c*R+i%R]=acc[c][j];
        }
    }
    if (lane<R && row0+lane<rows) {
        auto* p=parts+((size_t(row0+lane)*heads+head)*gridDim.x+split)*(H+2);
        p[H]=m; p[H+1]=sum;
    }
#else
    (void)q; (void)prefix_k; (void)prefix_v; (void)pending_k; (void)pending_v;
    (void)begin; (void)rows; (void)heads; (void)kv_heads; (void)split_keys; (void)parts;
#endif
}

__global__ void flash_merge(const float* parts, int splits, float* out) {
    const int row=blockIdx.x, c=threadIdx.x;
    parts+=size_t(row)*splits*(H+2);
    __shared__ float weight[16],inv;
    if (!c) {
        float m=-CUDART_INF_F,sum=0.f;
        for (int j=0; j<splits; ++j) m=fmaxf(m,parts[j*(H+2)+H]);
        for (int j=0; j<splits; ++j) {
            const auto* part=parts+j*(H+2);
            weight[j]=part[H+1]>0.f ? expf(part[H]-m) : 0.f;
            sum=fmaf(weight[j],part[H+1],sum);
        }
        inv=sum>0.f ? 1.f/sum : 0.f;
    }
    __syncthreads();
    float v=0.f;
    for (int j=0; j<splits; ++j) v=fmaf(weight[j],parts[j*(H+2)+c],v);
    out[size_t(row)*H+c]=v*inv;
}
} // namespace detail

inline void flash_attention(const float* q, const __half* prefix_k, const __half* prefix_v,
                            const __half* pending_k, const __half* pending_v, int pending_begin, int begin, int rows,
                            int heads, int kv_heads, float* parts, float* out, cudaStream_t stream) {
    constexpr int R=detail::R;
    const int splits=prefill_attention_splits(begin+rows);
    const int split_keys=((begin+rows+splits*R-1)/(splits*R))*R;
    const dim3 grid(splits,heads,(rows+R-1)/R);
    detail::flash_tile<<<grid,32,0,stream>>>(q,prefix_k,prefix_v,pending_k,pending_v,pending_begin,begin,rows,heads,kv_heads,split_keys,parts);
    detail::flash_merge<<<rows*heads,detail::H,0,stream>>>(parts,splits,out);
}
} // namespace ergo::prefill
