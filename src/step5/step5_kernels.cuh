#pragma once

#include "step5_cache.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <math_constants.h>
#include <cstdint>
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>

extern "C" __device__ float __nv_sinf(float);
extern "C" __device__ float __nv_cosf(float);
extern "C" __device__ float __nv_powf(float, float);

namespace step5::gpu {
constexpr int ix_dim = csa_proxy_width, ix_heads = 16, providers = 4;
constexpr float csa_score_scale = .5f; // 1/sqrt(4 indexer heads per provider)
constexpr int region = csa_region, budget = 512, selected = budget*region+region;
constexpr int tile = 256;

__device__ inline float warp_sum(float x) {
    for (int j = 16; j; j >>= 1) x += __shfl_xor_sync(0xffffffff, x, j);
    return x;
}
__device__ inline float bf16(float v) { return __bfloat162float(__float2bfloat16(v)); }
__device__ inline float sigmoid(float v) { return 1.f / (1.f + expf(-v)); }

// Step-5 rounds to E4M3FN with no saturation beyond the last rounding interval.
__device__ inline float e4m3(float x) {
    const float a=fabsf(x);
    if(a==0||!isfinite(a))return x;
    if(a>464.f)return CUDART_NAN_F;
    int exponent;
    frexpf(a,&exponent);
    const float step=ldexpf(1.f,max(exponent-4,-9));
    return copysignf(fminf(448.f,rintf(a/step)*step),x);
}
__global__ void norm(const float* x, const float* w, float* out, int d, float eps, bool bf16_in=false, bool bf16_out=false) {
    const int row = blockIdx.x, t = threadIdx.x;
    x += size_t(row)*d; out += size_t(row)*d;
    __shared__ float ss[8], inv;
    float sq = 0;
    for (int j = t; j < d; j += 256) {
        const float v = bf16_in ? bf16(x[j]) : x[j];
        sq += v*v;
    }
    sq = warp_sum(sq);
    if (!(t%32)) ss[t/32] = sq;
    __syncthreads();
    if (!t) {
        float q = 0;
        for (int j = 0; j < 8; ++j) q += ss[j];
        inv = rsqrtf(fmaxf(0, q/d) + eps);
    }
    __syncthreads();
    for (int j = t; j < d; j += 256) {
        const float v=(bf16_in?bf16(x[j]):x[j])*inv*(w?w[j]:1.f);
        out[j]=bf16_out?bf16(v):v;
    }
}

// Reference reduction order and BF16 round trips, with accurate libdevice trig even in a fast-math build.
__global__ void index_norm_rope(float* x,const float* w,const float* bias,int start,int heads,
                                float eps,float theta,bool layer_norm) {
    const int d=threadIdx.x, row=blockIdx.x;
    x+=size_t(row)*ix_dim;
    __shared__ float sum[ix_dim],squares[ix_dim],rotary[32];
    const float raw=bf16(x[d]);
    sum[d]=raw;squares[d]=raw*raw;
    __syncthreads();
    for(int stride=ix_dim/2;stride;stride/=2){
        if(d<stride){sum[d]+=sum[d+stride];squares[d]+=squares[d+stride];}
        __syncthreads();
    }
    const float mean=layer_norm?sum[0]/ix_dim:0.f;
    const float inv=rsqrtf(squares[0]/ix_dim-mean*mean+eps);
    float value=bf16((raw-mean)*inv*(bf16(w[d])+(layer_norm?0.f:1.f))+(bias?bf16(bias[d]):0.f));
    if(d<32)rotary[d]=value;
    __syncthreads();
    if(d<32){
        const int j=d%16;
        const float angle=(start+row/heads)*__fdiv_rn(1.f,__nv_powf(theta,float(j)/16));
        const float c=bf16(__nv_cosf(angle)),s=bf16(__nv_sinf(angle));
        value=bf16(d<16?rotary[j]*c-rotary[j+16]*s:rotary[j]*s+rotary[j+16]*c);
    }
    x[d]=value;
}
// Concatenate two dense rows without submitting two DMA copies per token.
__global__ void concat_rows(const float* a,const float* b,float* out,int rows,int dim) {
    const size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x, width=2*size_t(dim);
    if(i>=size_t(rows)*width)return;
    const size_t j=i%width, row=i/width;
    out[i]=j<size_t(dim)?a[row*dim+j]:b[row*dim+j-dim];
}

__global__ void rope(float* v, int width, int heads, int rot, int start, float theta,
                     const float* factors) {
    const int i = threadIdx.x, row = blockIdx.x, half = rot/2;
    if (i >= half) return;
    v += size_t(row)*width;
    const float angle = (start+row/heads) * powf(theta, -float(i)/half) / (factors ? factors[i] : 1.f);
    const float c = cosf(angle), s = sinf(angle);
    const float a=v[i], b=v[i+half];
    const float u=a*c-b*s, y=b*c+a*s;
    v[i]=u;
    v[i+half]=y;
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
__global__ void store_index(const float* k,const float* z,__nv_bfloat16* kz,int start,int capacity) {
    const int c=threadIdx.x, i=blockIdx.x;
    const size_t dst=size_t((start+i)%capacity)*2*ix_dim+c, src=size_t(i)*ix_dim+c;
    kz[dst]=__float2bfloat16(k[src]);kz[dst+ix_dim]=__float2bfloat16(z[src]);
}
__global__ void summarize(const __nv_bfloat16* kz,__half* summaries,int first,int capacity) {
    const int r=first+blockIdx.x,c=threadIdx.x;
    kz += size_t(r%(capacity/region))*region*ix_dim*2;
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
    summaries[size_t(r)*ix_dim+c]=__float2half(e4m3(bf16(den>0?num/fmaxf(den,1e-20f):0.f)));
}
__global__ void query_proxy(const float* q,__half* out,size_t n) {
    size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<n)out[i]=__float2half(e4m3(q[i]));
}
__device__ inline bool csa_visible(const __half* summaries,int r,int pos) {
    return r<pos/region&&isfinite(__half2float(summaries[size_t(r)*ix_dim]));
}
__device__ inline float csa_head_score(float dot,float weight) {
    return fmaxf(0.f,dot)*bf16(weight)*csa_score_scale;
}
__global__ void reduce_scores(const float* dots,const float* w,const __half* summaries,
                              float* scores,int nr,int n,int first) {
    size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=size_t(n)*providers*nr)return;
    const int r=i%nr, group=i/nr, q=group/providers;
    float s=-CUDART_INF_F;
    if(csa_visible(summaries,r,first+q)){
        s=0.f;
        for(int h=0;h<4;++h) {
            const int ih=(group%providers)*4+h;
            s+=csa_head_score(dots[(size_t(q)*ix_heads+ih)*nr+r],w[q*ix_heads+ih]);
        }
    }
    scores[i]=s;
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

// For medium-length prefixes, sort a bounded block once instead of repeatedly
// scanning all visible scores. The unsigned transform and stable tie order are
// the same as the streaming selector. Expand in ascending region order.
template<int Items>
__global__ void select_regions_block(const float* scores,int* ids,int nr,int first) {
    constexpr int threads=256,words=threads*Items/32;
    using Sort=cub::BlockRadixSort<unsigned,threads,Items,int>;
    using Scan=cub::BlockScan<int,threads>;
    __shared__ union {
        typename Sort::TempStorage sort;
        typename Scan::TempStorage scan;
    } scratch;
    __shared__ unsigned seen[words];
    __shared__ int picked[budget];
    const int group=blockIdx.x,t=threadIdx.x,p=first+group/providers,visible=p/region;
    scores+=size_t(group)*nr;
    unsigned keys[Items];
    int ranks[Items];
#pragma unroll
    for(int j=0;j<Items;++j){
        const int r=t*Items+j;
        keys[j]=r<visible?radix(scores[r]):0;
        ranks[j]=r;
    }
    if(t<words)seen[t]=0;
    Sort(scratch.sort).SortDescending(keys,ranks);
    __syncthreads();
#pragma unroll
    for(int j=0;j<Items;++j)if(t*Items+j<budget){
        const int r=ranks[j];
        atomicOr(seen+r/32,1u<<(r%32));
    }
    __syncthreads();
    unsigned bits=t<words?seen[t]:0;
    int offset=0;
    Scan(scratch.scan).ExclusiveSum(__popc(bits),offset);
    while(bits){
        const int b=__ffs(bits)-1;
        picked[offset++]=t*32+b;
        bits&=bits-1;
    }
    __syncthreads();
    for(int i=t;i<selected;i+=threads){
        int value=-1;
        if(i<budget*region)value=picked[i/region]*region+i%region;
        else if(i-budget*region<=p%region)value=visible*region+i-budget*region;
        ids[size_t(group)*selected+i]=value;
    }
}
__global__ void compare_regions(const int* chosen,const int* reference,int* errors,size_t n) {
    const size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<n&&chosen[i]!=reference[i])atomicExch(errors,1);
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
constexpr int attention_merge_short_tiles=33;
__global__ void attention_merge(const float* part,const float* stats,float* out,int tiles,
                                float min_delta=-INFINITY) {
    const int c=threadIdx.x,h=blockIdx.x;
    part+=size_t(h)*tiles*192;stats+=size_t(h)*tiles*2;
    __shared__ float weights[attention_merge_short_tiles],sum;
    if(!c){
        float m=-CUDART_INF_F;
        for(int i=0;i<tiles;++i)m=fmaxf(m,stats[i*2]);
        sum=0;
        for(int i=0;i<tiles;++i){
            const float delta=stats[2*i]-m;
            weights[i]=isfinite(stats[2*i])&&delta>=min_delta?expf(delta):0;
            sum+=weights[i]*stats[2*i+1];
        }
    }
    __syncthreads();
    float y=0;
    for(int i=0;i<tiles;++i)y+=weights[i]*part[size_t(i)*192+c];
    out[size_t(h)*192+c]=sum?y/sum:0;
}

// One block per query/head, with bounded shared memory regardless of the prefix length.
__global__ void attention_merge_long(const float* part,const float* stats,float* out,int tiles) {
    constexpr int width=192, warps=width/32;
    const int c=threadIdx.x,h=blockIdx.x;
    part+=size_t(h)*tiles*width;stats+=size_t(h)*tiles*2;
    __shared__ float warp_values[warps],weights[width],maximum,sum;
    float m=-CUDART_INF_F;
    for(int i=c;i<tiles;i+=width)m=fmaxf(m,stats[2*i]);
    for(int j=16;j;j>>=1)m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,j));
    if(c%32==0)warp_values[c/32]=m;
    __syncthreads();
    if(!c){
        maximum=warp_values[0];
        for(int i=1;i<warps;++i)maximum=fmaxf(maximum,warp_values[i]);
    }
    __syncthreads();
    float y=0,d=0;
    for(int at=0;at<tiles;at+=width){
        const int i=at+c;
        const float w=i<tiles&&isfinite(stats[2*i])?expf(stats[2*i]-maximum):0;
        if(i<tiles)d+=w*stats[2*i+1];
        weights[c]=w;
        __syncthreads();
        for(int j=0;j<min(tiles-at,width);++j)y+=weights[j]*part[size_t(at+j)*width+c];
        __syncthreads();
    }
    d=warp_sum(d);
    if(c%32==0)warp_values[c/32]=d;
    __syncthreads();
    if(!c){
        sum=0;
        for(int i=0;i<warps;++i)sum+=warp_values[i];
    }
    __syncthreads();
    out[size_t(h)*width+c]=sum?y/sum:0;
}
} // namespace step5::gpu
