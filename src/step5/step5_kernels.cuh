#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <math_constants.h>
#include <cstdint>

namespace step5::gpu {
constexpr int ix_dim = 256, ix_heads = 16, providers = 4;
constexpr int region = 8, budget = 512, selected = budget*region+region;
constexpr int tile = 256;

__device__ inline float warp_sum(float x) {
    for (int j = 16; j; j >>= 1) x += __shfl_xor_sync(0xffffffff, x, j);
    return x;
}
__device__ inline float bf16(float v) { return __bfloat162float(__float2bfloat16(v)); }
__device__ inline float sigmoid(float v) { return 1.f / (1.f + expf(-v)); }

// E4M3FN quantization, including subnormals and round to even. Finite Step-5 inputs are saturated at 448.
__device__ inline float e4m3(float x) {
    const float a = fminf(fabsf(x), 448.f);
    float unit = a < .015625f ? .001953125f : ldexpf(1.f, ilogbf(a)-3);
    return copysignf(nearbyintf(a / unit) * unit, x);
}
__global__ void norm(const float* x, const float* w, const float* b, float* out, int d, float eps, int mode) {
    // one row per block, modes 0: RMS, 1: index Q RMS, 2: index K LayerNorm
    const int row = blockIdx.x, t = threadIdx.x;
    x += size_t(row)*d; out += size_t(row)*d;
    __shared__ float ss[8], sm[8], inv, mean;
    float sum = 0, sq = 0;
    for (int j = t; j < d; j += 256) {
        const float v = mode ? bf16(x[j]) : x[j];
        sum += v; sq += v*v;
    }
    sq = warp_sum(sq); sum = warp_sum(sum);
    if (!(t%32)) { ss[t/32] = sq; sm[t/32] = sum; }
    __syncthreads();
    if (!t) {
        float a = 0, q = 0;
        for (int j = 0; j < 8; ++j) { a += sm[j]; q += ss[j]; }
        mean = mode == 2 ? a/d : 0;
        inv = rsqrtf(fmaxf(0, q/d - mean*mean) + eps);
    }
    __syncthreads();
    for (int j = t; j < d; j += 256) {
        float v = ((mode ? bf16(x[j]) : x[j])-mean) * inv;
        float g = w ? w[j] : 1;
        if (mode) g = bf16(g) + (mode == 1);
        v = v*g + (b ? (mode ? bf16(b[j]) : b[j]) : 0);
        out[j] = mode ? bf16(v) : v;
    }
}
// Concatenate two dense rows without submitting two DMA copies per token.
__global__ void concat_rows(const float* a,const float* b,float* out,int rows,int dim) {
    const size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x, width=2*size_t(dim);
    if(i>=size_t(rows)*width)return;
    const size_t j=i%width, row=i/width;
    out[i]=j<size_t(dim)?a[row*dim+j]:b[row*dim+j-dim];
}

__global__ void rope(float* v, int width, int heads, int rot, int start, float theta,
                     const float* factors, int mode) {
    const int i = threadIdx.x, row = blockIdx.x, half = rot/2;
    if (i >= half) return;
    v += size_t(row)*width;
    const float angle = (start+row/heads) * powf(theta, -float(i)/half) / (factors ? factors[i] : 1.f);
    float c = cosf(angle), s = sinf(angle);
    if (mode) { c = bf16(c); s = bf16(s); }
    const float a=v[i], b=v[i+half];
    const float u=a*c-b*s, y=b*c+a*s;
    v[i]=mode ? bf16(u) : u;
    v[i+half]=mode ? bf16(y) : y;
}
__global__ void to_f16(const float* x, __half* y, size_t n) {
    size_t i = size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i < n) y[i] = __float2half(x[i]);
}
__global__ void to_bf16(const float* x,__nv_bfloat16* y,size_t n) {
    size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<n)y[i]=__float2bfloat16(x[i]);
}
__global__ void round_bf16(const float* x, float* y, size_t n) {
    size_t i = size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i < n) y[i] = bf16(x[i]);
}
__global__ void activation(const float* g, const float* u, float* y, size_t n, float limit) {
    size_t i = size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i < n) {
        const float a = g[i]*sigmoid(g[i]);
        y[i] = limit > 0 ? fminf(a, limit)*fminf(limit, fmaxf(-limit,u[i])) : a*u[i];
    }
}
__global__ void add(float* y, const float* x, size_t n, float scale = 1) {
    size_t i = size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i < n) y[i] += x[i]*scale;
}
__global__ void sum_routes(float* dst,const float* out,const float* w,const int* routes,int n,int d,int used) {
    size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=size_t(n)*d)return;
    const auto* map=routes+(i/d)*used;
    float sum=dst[i];
    for(int j=0;j<used&&map[j]>=0;++j)sum+=out[size_t(map[j])*d+i%d]*w[map[j]];
    dst[i]=sum;
}
__global__ void attn_gate(float* a, const float* g, size_t n, int d) {
    size_t i = size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i < n) a[i] *= sigmoid(g[i/d]);
}
__global__ void quant_act(const float* x, int8_t* out, float* ds, int d) {
    const int lane = threadIdx.x, col = blockIdx.x*32+lane, row=blockIdx.y;
    const float a=x[size_t(row)*d+col];
    float m=fabsf(a);
    for (int j=16;j;j>>=1) m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,j));
    const float s=m/127.f;
    if (!lane) ds[size_t(row)*(d/32)+blockIdx.x]=s;
    out[size_t(row)*d+col]=(int8_t)(s ? rintf(a/s) : 0);
}
template<bool bf>
__global__ void narrow_to_f32(const uint16_t* x,float* y,size_t n) {
    size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<n) y[i]=bf?__uint_as_float(uint32_t(x[i])<<16):__half2float(__ushort_as_half(x[i]));
}
__global__ void narrow_to_f16(const uint16_t* x,__half* y,size_t n) {
    size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<n)y[i]=__float2half(__uint_as_float(uint32_t(x[i])<<16));
}

__device__ inline float read_kv(const uint8_t* row, int i, bool q8) {
    if (!q8) return __half2float(((const __half*)row)[i]);
    const uint8_t* p = row+(i/32)*34;
    return __half2float(*(const __half*)p)*((const int8_t*)p)[2+i%32];
}
__global__ void store_kv(const float* x, uint8_t* cache, int start, int capacity, int heads, bool q8) {
    const int idx = blockIdx.x, tid=threadIdx.x, d=192;
    const int pos = start+idx/heads;
    const float a = x[size_t(idx)*d+tid];
    const auto row = size_t(pos%capacity)*heads+idx%heads;
    if (!q8) { ((__half*)cache)[row*d+tid]=__float2half(a); return; }
    float m=fabsf(a);
    for (int j=16;j;j>>=1)m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,j));
    const float s=m/127.f;
    uint8_t* p=cache+row*204+(tid/32)*34;
    if (!(tid%32)) *(reinterpret_cast<__half*>(p))=__float2half(s);
    ((int8_t*)p)[2+tid%32]=(int8_t)(s ? roundf(a/s):0);
}
__global__ void store_index(const float* k,const float* z,__nv_bfloat16* kz,int start) {
    const int c=threadIdx.x, i=blockIdx.x;
    const size_t dst=size_t(start+i)*2*ix_dim+c, src=size_t(i)*ix_dim+c;
    kz[dst]=__float2bfloat16(k[src]);kz[dst+ix_dim]=__float2bfloat16(z[src]);
}
__global__ void summarize(const __nv_bfloat16* kz,__half* summaries,int first) {
    const int r=first+blockIdx.x,c=threadIdx.x;
    kz += size_t(r)*region*ix_dim*2;
    float m=-CUDART_INF_F;
    // The reference subtracts one maximum for the whole region. With the denominator
    // floor that choice also matters for extremely small weights.
    for(int j=0;j<region;++j)m=fmaxf(m,__bfloat162float(kz[(2*j+1)*ix_dim+c]));
    for(int j=16;j;j>>=1)m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,j));
    __shared__ float maxes[8], max_all;
    if(!(c%32))maxes[c/32]=m;
    __syncthreads();
    if(!c){m=maxes[0];for(int j=1;j<8;++j)m=fmaxf(m,maxes[j]);max_all=m;}
    __syncthreads();
    float num=0,den=0;
    for(int j=0;j<region;++j){
        const float w=expf(__bfloat162float(kz[(2*j+1)*ix_dim+c])-max_all);
        num+=w*__bfloat162float(kz[2*j*ix_dim+c]);den+=w;
    }
    summaries[size_t(r)*ix_dim+c]=__float2half(e4m3(bf16(num/fmaxf(den,1e-20f))));
}
__global__ void query_proxy(const float* q,__half* out,size_t n) {
    size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<n)out[i]=__float2half(e4m3(q[i]));
}
__global__ void reduce_scores(const float* dots,const float* w,float* scores,int nr,int n,int first) {
    size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=size_t(n)*providers*nr)return;
    const int r=i%nr, group=i/nr, q=group/providers;
    float s=0;
    for(int h=0;h<4;++h) {
        const int ih=(group%providers)*4+h;
        s+=fmaxf(dots[(size_t(q)*ix_heads+ih)*nr+r],0.f)*bf16(w[q*ix_heads+ih]);
    }
    scores[i]=r < (first+q)/region ? s*.015625f : -CUDART_INF_F;
}
__device__ inline unsigned radix(float f) {
    const unsigned i=__float_as_uint(f == 0 ? 0.f : f);
    return i & 0x80000000u ? ~i : i ^ 0x80000000u;
}
// A block selects one query/provider's region IDs. Write compact region IDs before expanding to token rows.
__global__ void select_regions(const float* scores,int* ids,int nr,int first,int count) {
    const int group=blockIdx.x,q=group/providers,p=first+q,t=threadIdx.x;
    const int visible=p/region;
    __shared__ unsigned prefix,mask;
    const int warp=t/32,lane=t%32;
    __shared__ int hist[8][16],bins[16],rank,nout,done,ties;
    __shared__ int picked[budget],chosen_count[8],tie_count[8];
    if (visible<=budget) {
        for(int i=t;i<selected;i+=256)ids[size_t(group)*selected+i]=i<=p?i:-1;
        return;
    }
    scores+=size_t(group)*nr;
    if(!t){prefix=mask=0;rank=budget;nout=ties=0;}
    __syncthreads();
    for(int shift=28;shift>=0;shift-=4){
        if(t<128)hist[t/16][t%16]=0;
        __syncthreads();
        for(int base=0;base<visible;base+=256){
            const int r=base+t;
            const auto v=r<visible?radix(scores[r]):0;
            const bool active=r<visible&&(v&mask)==prefix;
            const int digit=active?int((v>>shift)&15):16;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            const auto same=__match_any_sync(0xffffffff,digit);
            if(active && lane==__ffs(same)-1)atomicAdd(&hist[warp][digit],__popc(same));
#else
            if(active)atomicAdd(&hist[warp][digit],1);
#endif
        }
        __syncthreads();
        if(t<16){
            int sum=0;for(int w=0;w<8;++w)sum+=hist[w][t];
            bins[t]=sum;
        }
        __syncthreads();
        if(!t){
            int d=15;
            while(d>0&&rank>bins[d])rank-=bins[d--];
            mask|=15u<<shift;prefix|=unsigned(d)<<shift;
            done=rank==bins[d];
        }
        __syncthreads();
        if(done)break;
    }
    // Compact the matching rows in ascending region order, preserving tie order across warps.
    const unsigned before=(1u<<lane)-1;
    for(int base=0;base<visible;base+=256){
        int r=base+t;
        const auto v=r<visible?radix(scores[r])&mask:0;
        const bool tie=r<visible&&v==prefix;
        const unsigned equal=__ballot_sync(0xffffffff,tie);
        if(!lane)tie_count[warp]=__popc(equal);
        __syncthreads();
        int place=ties+__popc(equal&before);
        for(int w=0;w<warp;++w)place+=tie_count[w];
        const bool choose=r<visible&&(v>prefix||(tie&&place<rank));
        const unsigned bits=__ballot_sync(0xffffffff,choose);
        if(!lane)chosen_count[warp]=__popc(bits);
        __syncthreads();
        int dst=nout+__popc(bits&before);
        for(int w=0;w<warp;++w)dst+=chosen_count[w];
        if(choose)picked[dst]=r;
        __syncthreads();
        if(!t)for(int w=0;w<8;++w){nout+=chosen_count[w];ties+=tie_count[w];}
        __syncthreads();
    }
    for(int i=t;i<selected;i+=256){
        int x=-1;
        if(i<nout*region)x=picked[i/region]*region+i%region;
        else if(i-nout*region<=p%region)x=visible*region+i-nout*region;
        ids[size_t(group)*selected+i]=x;
    }
}

// One warp per query/head/tile. Online softmax and FP32 accumulators are reduced in a second pass.
__global__ void attention(const float* q,const uint8_t* k,const uint8_t* v,const int* ids,
                          float* partial,float* stats,int start,int batch,int heads,int kv_heads,
                          int slots,int window,int tiles,bool q8) {
    const int which=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    const int ti=which%tiles,head=(which/tiles)%heads,row=which/(tiles*heads);
    if(row>=batch)return;
    const int kv=head/(heads/kv_heads),p=start+row,rb=q8?204:384;
    const int* sel=ids?ids+(size_t(row)*providers+kv)*selected:nullptr;
    const int lo=window?max(0,p-window+1):0,hi=sel?selected:p-lo+1;
    q+=(size_t(row)*heads+head)*192;
    float a[6]={},qv[6],maxval=-CUDART_INF_F,sum=0;
    for(int c=0;c<6;++c)qv[c]=q[lane+32*c];
    for(int i=ti*tile;i<min((ti+1)*tile,hi);++i){
        const int at=sel?sel[i]:lo+i;
        if(at<0||at>p)break;
        const size_t off=(size_t(at%slots)*kv_heads+kv)*rb;
        float dot=0;
        for(int c=0;c<6;++c)dot+=qv[c]*read_kv(k+off,lane+32*c,q8);
        dot=warp_sum(dot)*0.07216878365f; // 1/sqrt(192)
        const float nm=fmaxf(maxval,dot), rescale=expf(maxval-nm), w=expf(dot-nm);
        for(int c=0;c<6;++c)a[c]=a[c]*rescale+w*read_kv(v+off,lane+32*c,q8);
        sum=sum*rescale+w;maxval=nm;
    }
    for(int c=0;c<6;++c)partial[size_t(which)*192+lane+32*c]=a[c];
    if(!lane){stats[2*which]=maxval;stats[2*which+1]=sum;}
}
__global__ void attention_merge(const float* part,const float* stats,float* out,int tiles) {
    const int c=threadIdx.x,h=blockIdx.x;
    part+=size_t(h)*tiles*192;stats+=size_t(h)*tiles*2;
    __shared__ float weights[33],sum;
    if(!c){
        float m=-CUDART_INF_F;
        for(int i=0;i<tiles;++i)m=fmaxf(m,stats[i*2]);
        sum=0;
        for(int i=0;i<tiles;++i){weights[i]=isfinite(stats[2*i])?expf(stats[2*i]-m):0;sum+=weights[i]*stats[2*i+1];}
    }
    __syncthreads();
    float y=0;
    for(int i=0;i<tiles;++i)y+=weights[i]*part[size_t(i)*192+c];
    out[size_t(h)*192+c]=sum?y/sum:0;
}
} // namespace step5::gpu
