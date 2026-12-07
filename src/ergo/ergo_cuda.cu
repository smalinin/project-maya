#include "ergo_cuda.hpp"
#include "ergo_prefill_attention.cuh"
#include "ergo_shared_ffn.hpp"
#include <cub/block/block_scan.cuh>
#include "ergo_expert_cache.hpp"
#include "ergo_split_tg.hpp"
#include "ds4_iq.cuh"

#include <cuda_fp16.h>
#include <math_constants.h>
#include <cublas_v2.h>
#include <cub/block/block_radix_sort.cuh>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <future>
#include <mutex>
#include <cstdlib>
#include <iostream>
#include <numeric>

namespace ergo {
namespace {
namespace iq = maya::ds4::gguf::iq;
using Clock = std::chrono::steady_clock;
uint64_t ns_since(Clock::time_point start) {
    return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count());
}

void ck(cudaError_t v, const char* op) {
    if (v != cudaSuccess) throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(v));
}
void cb(cublasStatus_t v, const char* op) {
    if (v != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(op) + ": cublas status " + std::to_string(v));
}

unsigned tg_sample_interval() {
    const auto* value = std::getenv("MAYA_ERGO_TG_PROFILE_EVERY");
    if (!value || !*value) return 0;
    const std::string_view s(value);
    unsigned n = 0;
    const auto [end,error] = std::from_chars(s.data(),s.data()+s.size(),n);
    if (error!=std::errc{} || end!=s.data()+s.size())
        throw std::runtime_error("MAYA_ERGO_TG_PROFILE_EVERY needs a nonnegative integer (0 disables profiling)");
    return n;
}

bool enabled(const char* name) {
    const auto* value = std::getenv(name);
    return !value || std::string_view(value)!="0";
}

// Opt-in long-context decode. A value of zero keeps the reference kernels.
int tg_kv_min(const char* name) {
    const auto* value=std::getenv(name);
    if (!value || !*value) return 0;
    const std::string_view s(value);
    int n=0;
    const auto [end,error]=std::from_chars(s.data(),s.data()+s.size(),n);
    if (error!=std::errc{} || end!=s.data()+s.size() || (n!=0 && (n<1024 || n>131072)))
        throw std::runtime_error(std::string(name)+" needs 0 or a threshold in [1024,131072]");
    return n;
}

bool requested(const char* name) {
    const auto* value=std::getenv(name);
    return value && std::string_view(value)=="1";
}

// Bound the event pool up front. On a sampled step, enqueue markers on the
// existing stream and read their timing only after its usual end-of-GPU wait.
struct TgTimeline {
    TgTimeline() = default;
    TgTimeline(const TgTimeline&) = delete;
    TgTimeline& operator=(const TgTimeline&) = delete;
    ~TgTimeline() {
        for (const auto& m : marks) if (m.event) (void)cudaEventDestroy(m.event);
    }
    bool sampling() const { return active; }
    void provision(size_t capacity) {
        marks.resize(capacity);
        for (auto& m : marks) ck(cudaEventCreate(&m.event),"create Ergo TG timing event");
    }
    void begin(bool sample, cudaStream_t stream) {
        used = 0;
        active = sample;
        layer = no_layer;
        mark(TgPhase::edge,stream);
    }
    void enter(size_t l, cudaStream_t stream) {
        layer = l;
        mark(TgPhase::qkv,stream);
    }
    void leave(TgPhase phase, cudaStream_t stream) {
        layer = no_layer;
        mark(phase,stream);
    }
    void mark(TgPhase phase, cudaStream_t stream) {
        if (!active || (used && marks[used-1].phase==phase && marks[used-1].layer==layer)) return;
        if (used==marks.size()) throw std::runtime_error("Ergo TG timing event pool exhausted");
        auto& m = marks[used++];
        m.phase = phase;
        m.layer = layer;
        ck(cudaEventRecord(m.event,stream),"record Ergo TG timing event");
    }
    void read(ExpertStats& stat, TgSplitTrace* trace, size_t gpu) {
        if (!active) return;
        active = false;
        for (size_t i=1; i<used; ++i) {
            float ms = 0;
            ck(cudaEventElapsedTime(&ms,marks[i-1].event,marks[i].event),"read Ergo TG timing events");
            const auto& m=marks[i-1];
            stat.tg_sample_ms[size_t(m.phase)] += ms;
            if (!trace) continue;
            if (m.layer==no_layer) {
                trace->edge_ms[gpu]+=ms;
                continue;
            }
            auto& timing=trace->layers[m.layer];
            switch (m.phase) {
                case TgPhase::qkv: timing.qkv+=ms; break;
                case TgPhase::attention_kv: timing.kv+=ms; break;
                case TgPhase::attention_out: timing.attention_out+=ms; break;
                case TgPhase::dense_ffn: timing.dense+=ms; break;
                case TgPhase::routing: timing.routing+=ms; break;
                case TgPhase::experts: timing.experts+=ms; break;
                case TgPhase::h2d: timing.h2d+=ms; break;
                default: break;
            }
        }
        ++stat.tg_samples;
    }
private:
    static constexpr size_t no_layer = size_t(-1);
    struct Mark { cudaEvent_t event{}; TgPhase phase{}; size_t layer{no_layer}; };
    std::vector<Mark> marks;
    size_t used{};
    size_t layer{no_layer};
    bool active{};
};

__device__ float warp_sum(float x) {
    for (int d = 16; d; d >>= 1) x += __shfl_down_sync(0xffffffff, x, d);
    return x;
}
template <bool Max>
__device__ float reduce256(float x) {
    __shared__ float part[8], out;
    int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    for (int d = 16; d; d >>= 1) {
        float v = __shfl_down_sync(0xffffffff, x, d);
        x = Max ? fmaxf(x, v) : x + v;
    }
    if (!lane) part[warp] = x;
    __syncthreads();
    if (!warp) {
        x = lane < 8 ? part[lane] : (Max ? -CUDART_INF_F : 0.f);
        for (int d = 16; d; d >>= 1) {
            float v = __shfl_down_sync(0xffffffff, x, d);
            x = Max ? fmaxf(x, v) : x + v;
        }
        if (!lane) out = x;
    }
    __syncthreads();
    float result = out;
    __syncthreads();
    return result;
}

__device__ __forceinline__ void rms_row(float* out, const float* data, const float* w, int width, float eps,
                                        const float* residual, const float* scale, float gain, bool accumulate) {
    float s = 0;
    for (int i = threadIdx.x; i < width; i += blockDim.x) s += data[i] * data[i];
    const float inv = rsqrtf(reduce256<false>(s) / float(width) + eps);
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        float& dst = out[i];
        const float base = data[i] * inv * w[i];
        if (accumulate) dst = fmaf(base,gain,dst);
        else {
            float y = base * gain;
            if (residual) y += residual[i] * scale[i];
            dst = y;
        }
    }
}
// Out and input may alias. Optional residual, accumulation, and per-head shared weights.
__global__ void rms(float* out, const float* in, const float* w, int width, float eps,
                    const float* residual, const float* scale, float gain, bool accumulate) {
    const size_t off = size_t(blockIdx.x)*width;
    rms_row(out+off,in+off,w,width,eps,residual,scale,gain,accumulate);
}
__global__ void rms_expert_tile(float* out, const float* in, const float* w, const int* order, int width, float eps) {
    const int row = blockIdx.x;
    rms_row(out+size_t(order[row])*width,in+size_t(row)*width,w,width,eps,nullptr,nullptr,1,false);
}
__global__ void rope(float* qk, int width, int rot, int pos, float base, bool neox = false) {
    float* row = qk + size_t(blockIdx.x) * width;
    for (int i = threadIdx.x; i < rot / 2; i += blockDim.x) {
        const float theta = float(pos) * powf(base, -2.0f * float(i) / float(rot));
        float s, c;
        sincosf(theta, &s, &c);
        const int a = neox ? i : 2*i, b = neox ? i+rot/2 : 2*i+1;
        const float x = row[a], y = row[b];
        row[a] = x*c - y*s;
        row[b] = x*s + y*c;
    }
}
__global__ void relu_sq(float* x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { const float v = fmaxf(0, x[i]); x[i] = v * v; }
}
__global__ void add(float* out, const float* residual, int width) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) out[i] += residual[i];
}
__global__ void kv_write(__half* k, __half* v, const float* key, const float* val, int width, int slot) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) {
        k[size_t(slot) * width + i] = __float2half_rn(key[i]);
        v[size_t(slot) * width + i] = __float2half_rn(val[i]);
    }
}
template <bool Pending = false, bool Contiguous = false, bool WindowBatch = false>
__global__ void scores(float* dst, const float* q, const __half* k, int head_dim, int kv_heads,
                       int ratio, int cap, int start, int count, const __half* batch = nullptr, int begin = 0) {
    const int stride=count;
    if constexpr (WindowBatch) {
        const int pos=start+int(blockIdx.z);
        count=min(pos+1,stride);
        start=pos+1-count;
        dst+=size_t(blockIdx.z)*gridDim.y*stride;
        q+=size_t(blockIdx.z)*gridDim.y*head_dim;
    }
    const int qh = blockIdx.y, kh = qh / ratio, lane = threadIdx.x & 31;
    const int j = blockIdx.x * 8 + threadIdx.x / 32;
    if (j >= count) return;
    const int pos = start+j;
    const auto* src = Pending && pos >= begin ? batch : k;
    const size_t slot = Contiguous ? pos : (Pending && pos >= begin ? pos-begin : pos%cap);
    const __half* row = src + (slot * kv_heads + kh) * head_dim;
    const float* qry = q + qh * head_dim;
    float dist = 0.f;
    for (int c = lane; c < head_dim; c += 32) dist += qry[c] * __half2float(row[c]);
    const float s = warp_sum(dist);
    if (!lane) dst[size_t(qh) * stride + j] = s * rsqrtf(float(head_dim));
}
__device__ __forceinline__ void softmax_row(float* row, int count) {
    float m = -CUDART_INF_F;
    for (int j = threadIdx.x; j < count; j += blockDim.x) m = fmaxf(m, row[j]);
    m = reduce256<true>(m);
    float s = 0;
    for (int j = threadIdx.x; j < count; j += blockDim.x) {
        const float a = expf(row[j] - m);
        row[j] = a;
        s += a;
    }
    s = reduce256<false>(s);
    for (int j = threadIdx.x; j < count; j += blockDim.x) row[j] /= s;
}
__global__ void softmax(float* dst, int count) {
    softmax_row(dst + size_t(blockIdx.x) * count,count);
}
// Keep the reference softmax reduction and AV accumulation order. The
// block writes normalized scores and consumes them itself, and the global
// cache has no ring wrap. Four consecutive values can be fetched up front.
__global__ void softmax_mix_global(float* dst,float* scores,const __half* v,
                                   int count,int kv_heads,int ratio) {
    constexpr int width=128;
    const int head=blockIdx.x, c=threadIdx.x;
    float* row=scores+size_t(head)*count;
    softmax_row(row,count);
    __syncthreads();
    if (c>=width) return;
    const size_t stride=size_t(kv_heads)*width;
    const __half* value=v+size_t(head/ratio)*width+c;
    float sum=0.f;
    int j=0;
    for (;j+3<count;j+=4) {
        const float v0=__half2float(value[size_t(j)*stride]);
        const float v1=__half2float(value[size_t(j+1)*stride]);
        const float v2=__half2float(value[size_t(j+2)*stride]);
        const float v3=__half2float(value[size_t(j+3)*stride]);
        sum+=row[j]*v0;
        sum+=row[j+1]*v1;
        sum+=row[j+2]*v2;
        sum+=row[j+3]*v3;
    }
    for (;j<count;++j) sum+=row[j]*__half2float(value[size_t(j)*stride]);
    dst[size_t(head)*width+c]=sum;
}

constexpr int tg_tile = 128;
constexpr int tg_head_width = 128;
constexpr int tg_partial_width = tg_head_width+2;
constexpr int tg_tiled_max_context = 131072;

size_t tiled_attention_workspace(int heads, int context) {
    return size_t(heads)*((context+tg_tile-1)/tg_tile)*tg_partial_width;
}

// Each CTA shares one KV head's tile across its query heads. A tile carries
// its own max and mass so the merge stays stable at long context lengths.
__global__ void tiled_attention_partials(float* partial, const float* query, const __half* keys,
                                         const __half* values, int count, int heads, int kv_heads, int ratio) {
    __shared__ __half data[tg_tile*tg_head_width];
    __shared__ float weight[8*tg_tile];
    const int tid=threadIdx.x, lane=tid%32, group_head=tid/32;
    const int kh=blockIdx.y, qh=kh*ratio+group_head;
    const int begin=blockIdx.x*tg_tile, rows=min(tg_tile,count-begin);
    for (int j=tid;j<rows*tg_head_width;j+=blockDim.x)
        data[j]=keys[(size_t(begin+j/tg_head_width)*kv_heads+kh)*tg_head_width+j%tg_head_width];
    __syncthreads();

    float* row=weight+group_head*tg_tile;
    float maximum=-CUDART_INF_F, mass=0.f;
    if (group_head<ratio) {
        const float* q=query+size_t(qh)*tg_head_width+lane;
        const float q0=q[0], q1=q[32], q2=q[64], q3=q[96];
        for (int j=0;j<rows;++j) {
            const auto* k=data+j*tg_head_width+lane;
            float dot=q0*__half2float(k[0]);
            dot=fmaf(q1,__half2float(k[32]),dot);
            dot=fmaf(q2,__half2float(k[64]),dot);
            dot=fmaf(q3,__half2float(k[96]),dot);
            const float score=warp_sum(dot)*rsqrtf(float(tg_head_width));
            if (!lane) row[j]=score;
        }
        __syncwarp();
        for (int j=lane;j<rows;j+=32) maximum=fmaxf(maximum,row[j]);
        for (int i=16;i;i/=2) maximum=fmaxf(maximum,__shfl_xor_sync(0xffffffff,maximum,i));
        for (int j=lane;j<rows;j+=32) {
            const float w=expf(row[j]-maximum);
            mass+=w;
            row[j]=w;
        }
        mass=warp_sum(mass);
        __syncwarp();
    }
    __syncthreads();
    for (int j=tid;j<rows*tg_head_width;j+=blockDim.x)
        data[j]=values[(size_t(begin+j/tg_head_width)*kv_heads+kh)*tg_head_width+j%tg_head_width];
    __syncthreads();
    if (group_head>=ratio) return;

    float out[4]{};
    for (int j=0;j<rows;++j) {
        const auto* v=data+j*tg_head_width+lane;
        const float w=row[j];
        #pragma unroll
        for (int i=0;i<4;++i) out[i]=fmaf(w,__half2float(v[i*32]),out[i]);
    }
    auto* dst=partial+(size_t(blockIdx.x)*heads+qh)*tg_partial_width;
    #pragma unroll
    for (int i=0;i<4;++i) dst[i*32+lane]=out[i];
    if (!lane) {
        dst[tg_head_width]=maximum;
        dst[tg_head_width+1]=mass;
    }
}

__global__ void tiled_attention_merge(float* out,const float* partial,int heads,int tiles) {
    extern __shared__ float weight[];
    const int qh=blockIdx.x, tid=threadIdx.x;
    const auto* row=partial+size_t(qh)*tg_partial_width;
    const size_t stride=size_t(heads)*tg_partial_width;
    float maximum=-CUDART_INF_F;
    for (int j=tid;j<tiles;j+=blockDim.x)
        maximum=fmaxf(maximum,row[size_t(j)*stride+tg_head_width]);
    maximum=reduce256<true>(maximum);
    float mass=0.f;
    for (int j=tid;j<tiles;j+=blockDim.x) {
        const auto* item=row+size_t(j)*stride;
        const float w=expf(item[tg_head_width]-maximum);
        weight[j]=w;
        mass+=w*item[tg_head_width+1];
    }
    mass=reduce256<false>(mass);
    if (tid>=tg_head_width) return;
    float value=0.f;
    for (int j=0;j<tiles;++j) value=fmaf(weight[j],row[size_t(j)*stride+tid],value);
    out[size_t(qh)*tg_head_width+tid]=value/mass;
}

template <bool Pending = false, bool WindowBatch = false>
__global__ void mix_values(float* dst, const float* attn, const __half* v, int width, int kv_heads,
                           int ratio, int cap, int start, int count, const __half* batch = nullptr, int begin = 0) {
    const int stride=count;
    if constexpr (WindowBatch) {
        const int pos=start+int(blockIdx.z);
        count=min(pos+1,stride);
        start=pos+1-count;
        attn+=size_t(blockIdx.z)*gridDim.y*stride;
        dst+=size_t(blockIdx.z)*gridDim.y*width;
    }
    const int h = blockIdx.y, kh = h / ratio, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= width) return;
    const float* s = attn + size_t(h) * stride;
    float sum = 0;
    for (int j = 0; j < count; ++j) {
        const int pos = start+j;
        const auto* src = Pending && pos >= begin ? batch : v;
        const size_t slot = Pending && pos >= begin ? pos-begin : pos%cap;
        sum += s[j] * __half2float(src[(slot * kv_heads + kh) * width + c]);
    }
    dst[h*width + c] = sum;
}

// Borrow query tiling from Inkling 2, but retain the Ergo reference's F32
// arithmetic. A warp reuses one F16 K cell across the queries in this tile.
// Each query follows exactly the scalar loop and warp reduction of scores().
__global__ void prefill_scores_group(float* dst, const float* q, const __half* k, const __half* pending,
                                    int batch_start, int group_start, int rows, int heads,
                                    int kv_heads, int dim) {
    constexpr int G=prefill_attention_group;
    const int h=blockIdx.y, kh=h/(heads/kv_heads), lane=threadIdx.x&31;
    const int key=blockIdx.x*8+threadIdx.x/32, stride=group_start+rows;
    if (key>=stride) return;
    const auto* src=key>=batch_start ? pending : k;
    const size_t slot=key>=batch_start ? key-batch_start : key;
    const auto* row=src+(slot*kv_heads+kh)*dim;
    const int first=max(0,key-group_start);
    float sums[G]{};
    for (int c=lane; c<dim; c+=32) {
        const float k_value=__half2float(row[c]);
        #pragma unroll
        for (int r=0; r<G; ++r)
            if (r>=first && r<rows) sums[r]+=q[(size_t(r)*heads+h)*dim+c]*k_value;
    }
    #pragma unroll
    for (int r=0; r<G; ++r) if (r>=first && r<rows) {
        const float v=warp_sum(sums[r]);
        if (!lane) dst[(size_t(r)*heads+h)*stride+key]=v*rsqrtf(float(dim));
    }
}

__global__ void prefill_softmax_group(float* scores, int group_start, int rows) {
    const int head=blockIdx.x, r=blockIdx.y, stride=group_start+rows;
    softmax_row(scores+(size_t(r)*gridDim.x+head)*stride,group_start+r+1);
}

__global__ void prefill_values_group(float* dst, const float* attn, const __half* v, const __half* pending,
                                    int batch_start, int group_start, int rows, int heads,
                                    int kv_heads, int dim) {
    constexpr int G=prefill_attention_group;
    const int h=blockIdx.y, kh=h/(heads/kv_heads), c=blockIdx.x*blockDim.x+threadIdx.x;
    if (c>=dim) return;
    const int stride=group_start+rows;
    float sums[G]{};
    for (int key=0; key<stride; ++key) {
        const auto* src=key>=batch_start ? pending : v;
        const size_t slot=key>=batch_start ? key-batch_start : key;
        const float value=__half2float(src[(slot*kv_heads+kh)*dim+c]);
        #pragma unroll
        for (int r=0; r<G; ++r)
            if (r<rows && key<=group_start+r) sums[r]+=attn[(size_t(r)*heads+h)*stride+key]*value;
    }
    #pragma unroll
    for (int r=0; r<G; ++r)
        if (r<rows) dst[(size_t(r)*heads+h)*dim+c]=sums[r];
}

void prefill_attention_grouped(const float* q, const __half* k, const __half* v,
                               const __half* pending_k, const __half* pending_v, int begin, int count,
                               int heads, int kv_heads, int dim, float* scores, float* out, cudaStream_t s) {
    for (int i=0; i<count; i+=prefill_attention_group) {
        const int rows=std::min(prefill_attention_group,count-i), pos=begin+i;
        const size_t offset=size_t(i)*heads*dim;
        prefill_scores_group<<<dim3((pos+rows+7)/8,heads),256,0,s>>>(scores,q+offset,k,pending_k,
                                                                         begin,pos,rows,heads,kv_heads,dim);
        prefill_softmax_group<<<dim3(heads,rows),256,0,s>>>(scores,pos,rows);
        prefill_values_group<<<dim3((dim+127)/128,heads),128,0,s>>>(out+offset,scores,v,pending_v,
                                                                       begin,pos,rows,heads,kv_heads,dim);
    }
}

// Each block normalizes one query's chronological window.
__global__ void swa_prompt_softmax(float* scores,int pos,int heads,int cap) {
    softmax_row(scores+(size_t(blockIdx.y)*heads+blockIdx.x)*cap,min(cap,pos+int(blockIdx.y)+1));
}

__global__ void sum_experts(float* dst, const float* results, const float* gains, int width, int top) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    const size_t row = size_t(blockIdx.y)*top;
    float sum = 0.f;
    for (int j = 0; j < top; ++j)
        sum = fmaf(results[(row+j)*width+i],gains[row+j],sum);
    dst[size_t(blockIdx.y)*width+i] = sum;
}
constexpr int resident_route_experts = 256;
constexpr int resident_route_top = 8;

// Use the same FP32 rounding boundaries on both sides of the resident
// route. A different expf can shift a gain by one ULP and later move an
// activation across an INT8 rounding boundary.
__host__ __device__ float resident_sigmoid(float x) {
    const float denominator=1.f+float(exp(-double(x)));
#ifdef __CUDA_ARCH__
    return __fdiv_rn(1.f,denominator);
#else
    return 1.f/denominator;
#endif
}

template<bool Batch=false>
__global__ void select_resident_experts(const float* router, const float* bias, int count,
                                        bool normalize, float scale, int* picks, float* gains, int* histogram=nullptr) {
    if constexpr (Batch) {
        router+=size_t(blockIdx.x)*count;
        picks+=size_t(blockIdx.x)*resident_route_top;
        gains+=size_t(blockIdx.x)*resident_route_top;
    }
    using Sort = cub::BlockRadixSort<float,resident_route_experts,1,int>;
    __shared__ Sort::TempStorage storage;
    __shared__ float probabilities[resident_route_experts];
    __shared__ int selected[resident_route_top];
    const int id=threadIdx.x;
    float score=-CUDART_INF_F;
    if (id<count) {
        const float q=resident_sigmoid(router[id]);
        probabilities[id]=q;
        score=q+bias[id];
        if (isnan(score)) score=-CUDART_INF_F;
    }
    // Radix sort is stable. Equivalent scores retain ascending expert ID.
    float keys[1]={score};
    int ids[1]={id};
    Sort(storage).SortDescending(keys,ids);
    if (id<resident_route_top) selected[id]=ids[0];
    __syncthreads();
    if (!id) {
        float sum=0.f;
        for (int e : selected) sum+=probabilities[e];
        const float denom=normalize ? fmaxf(sum,0x1p-14f) : 1.f;
        for (int j=0; j<resident_route_top; ++j) {
            picks[j]=selected[j];
            if constexpr (Batch) atomicAdd(histogram+selected[j],1);
            gains[j]=__fmul_rn(__fdiv_rn(probabilities[selected[j]],denom),scale);
        }
    }
}

// One block computes both expert row boundaries and the dense list of GEMV tiles.
__global__ void make_expert_tiles(int* cursor,int experts,iq::ExpertTile* tiles,int* tile_count) {
    using Scan=cub::BlockScan<int,resident_route_experts>;
    __shared__ Scan::TempStorage tmp;
    const int expert=threadIdx.x, rows=expert<experts ? cursor[expert] : 0;
    int first,base,total;
    Scan(tmp).ExclusiveSum(rows,first);
    __syncthreads();
    Scan(tmp).ExclusiveSum((rows+7)/8,base,total);
    if (!expert) *tile_count=total;
    if (expert<experts) cursor[expert]=first;
    for (int j=0;j<rows;j+=8) tiles[base+j/8]={expert,first+j,min(8,rows-j)};
}

__global__ void bucket_prompt_rows(const int* picks,int pairs,int* cursor,int* order,int* inverse) {
    const int entry=blockIdx.x*blockDim.x+threadIdx.x;
    if (entry>=pairs) return;
    const int sorted=atomicAdd(cursor+picks[entry],1);
    order[sorted]=entry;
    inverse[entry]=sorted;
}

__global__ void normalize_sorted_experts(float* y,const int* picks,const int* order,
                                        const float* norm,int width,float epsilon) {
    const int sorted=blockIdx.x;
    float* row=y+size_t(sorted)*width;
    rms_row(row,row,norm+size_t(picks[order[sorted]])*width,width,epsilon,nullptr,nullptr,1.f,false);
}

__global__ void sum_sorted_experts(float* out,const float* rows,const int* inverse,
                                  const float* gains,int width,int top) {
    const int col=blockIdx.x*blockDim.x+threadIdx.x;
    if (col>=width) return;
    const int first=blockIdx.y*top;
    float sum=0.f;
    for (int k=0;k<top;++k) sum=fmaf(rows[size_t(inverse[first+k])*width+col],gains[first+k],sum);
    out[size_t(blockIdx.y)*width+col]=sum;
}

__global__ void normalize_resident_experts(float* y, const float* in, const float* norm,
                                          const int* picks, int width, float epsilon) {
    const size_t row=blockIdx.x;
    rms_row(y+row*width,in+row*width,norm+size_t(picks[row])*width,width,epsilon,nullptr,nullptr,1.f,false);
}

__device__ __forceinline__ void quantize_block(float f, int8_t* q, float* scale, int b, int i) {
    float a = fabsf(f);
    for (int j = 16; j; j >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, j));
    const float s = a / 127.f;
    if (i == 0) scale[b] = s;
    q[b*32+i] = s == 0.f ? 0 : int8_t(__float2int_rn(f / s));
}
__global__ void quantize(const float* x, int8_t* q, float* scale) {
    const int b = blockIdx.x, i = threadIdx.x;
    quantize_block(x[b*32+i],q,scale,b,i);
}
__global__ void quantize_expert_tile(const float* x, int8_t* q, float* scale, int width,
                                    const int* order, int top) {
    const int row = blockIdx.y, b = blockIdx.x, i = threadIdx.x;
    const int source = order ? order[row]/top : row;
    quantize_block(x[size_t(source)*width+b*32+i],q,scale,row*(width/32)+b,i);
}
__global__ void quantize_relu_sq(const float* x, int8_t* q, float* scale) {
    const int b=blockIdx.x, i=threadIdx.x;
    const float v=fmaxf(0.f,x[b*32+i]);
    quantize_block(v*v,q,scale,b,i);
}

__device__ __forceinline__ float e4m3fn(uint8_t q) {
    const unsigned exponent = (q >> 3) & 15, mantissa = q & 7;
    if ((q & 127)==127) return __uint_as_float(0x7fc00000);
    const float v = exponent ? __uint_as_float(((exponent+120)<<23)|(mantissa<<20))
                             : float(mantissa)*0x1p-9f;
    return (q & 128) ? -v : v;
}
__device__ __forceinline__ float ue8m0(uint8_t x) {
    return x==255 ? __uint_as_float(0x7fc00000) :
           x ? __uint_as_float(unsigned(x)<<23) : __uint_as_float(0x00400000u);
}
__global__ void mxfp8_row(const uint8_t* w, const uint8_t* scales, float* out, int k) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i<k) out[i] = e4m3fn(w[i])*ue8m0(scales[i/32]);
}
// One warp per output channel. For multiple input rows the same decoded
// weight serves independent F32 accumulators with the same per-row sum order.
template <int Tile>
__global__ void mxfp8_mv(const uint8_t* w, const uint8_t* scales, const float* x, float* out,
                         int k, int n, int x_stride, int out_stride) {
    __shared__ float table[256];
    const int t=threadIdx.x, row=blockIdx.x*8+t/32, lane=t%32;
    table[t]=e4m3fn(uint8_t(t));
    __syncthreads();
    if (row>=n) return;
    const auto* values = w+size_t(row)*k;
    const auto* exponents = scales+size_t(row)*(k/32);
    const auto* inputs = x+size_t(blockIdx.y)*Tile*x_stride;
    auto* results = out+size_t(blockIdx.y)*Tile*out_stride;
    float acc[Tile]{};
    for (int i=lane;i<k;i+=32) {
        const float weight = table[values[i]]*ue8m0(exponents[i/32]);
        #pragma unroll
        for (int t=0;t<Tile;++t) acc[t]=fmaf(weight,inputs[size_t(t)*x_stride+i],acc[t]);
    }
    #pragma unroll
    for (int t=0;t<Tile;++t) {
        const float y=warp_sum(acc[t]);
        if (!lane) results[size_t(t)*out_stride+row]=y;
    }
}

// Magnitude stores W D H / 16; the input needs the matching H D x / 16.
// The sidecar holds D for every input coordinate, not merely one block.
__global__ void ergo_rht256(const float* in, float* out, const uint8_t* signs, int width) {
    __shared__ float block[256];
    const int lane=threadIdx.x, i=blockIdx.x*256+lane;
    const size_t j = size_t(blockIdx.y)*width+i;
    block[lane]=(signs[i/8] & (1u << (i%8))) ? -in[j] : in[j];
    __syncthreads();
    for (int bit=1;bit<256;bit*=2) {
        const float left=block[lane & ~bit], right=block[lane | bit];
        __syncthreads();
        block[lane]=(lane & bit) ? left-right : left+right;
        __syncthreads();
    }
    out[j]=block[lane]*0x1p-4f;
}

template <typename T>
__global__ void convert_mv(const T* w, const float* x, float* out, int k, int nr) {
    const int r = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (r >= nr) return;
    float sum = 0;
    for (int j = lane; j < k; j += 32) {
        const auto v = w[size_t(r)*k + j];
        float f;
        if constexpr (sizeof(T) == 2) {
            if constexpr (std::is_same_v<T, __half>) f = __half2float(v);
            else f = __uint_as_float(uint32_t(v) << 16);
        } else f = v;
        sum += f * x[j];
    }
    sum = warp_sum(sum);
    if (lane == 0) out[r] = sum;
}
template <typename T>
__global__ void convert_row(const T* w, float* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if constexpr (std::is_same_v<T, __half>) out[i] = __half2float(w[i]);
    else if constexpr (std::is_same_v<T, uint16_t>) out[i] = __uint_as_float(uint32_t(w[i]) << 16);
    else out[i] = w[i];
}

// Resident weights leave RAM as soon as the upload completes. Linux direct reads avoid
// populating hundreds of GiB of file cache just to copy those bytes to VRAM. Fault the
// cold weights through the original mmap as needed during inference.
class StartupReader {
public:
    explicit StartupReader(const std::vector<std::filesystem::path>& paths) {
#if defined(__linux__) && defined(O_DIRECT)
        buffer_ = std::aligned_alloc(alignment, chunk + alignment);
        if (!buffer_) return;
        try {
            files_.reserve(paths.size());
            for (const auto& file : paths)
                files_.push_back(::open(file.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT));
        } catch (...) {
            for (int fd : files_) if (fd >= 0) ::close(fd);
            std::free(buffer_);
            throw;
        }
#else
        (void)paths;
#endif
    }
    StartupReader(const StartupReader&) = delete;
    ~StartupReader() {
#if defined(__linux__) && defined(O_DIRECT)
        for (int fd : files_) if (fd >= 0) ::close(fd);
        std::free(buffer_);
#endif
    }

    void upload(void* device, const Tensor& t, uint64_t relative, size_t n) {
        size_t copied = 0;
#if defined(__linux__) && defined(O_DIRECT)
        if (n >= MiB && buffer_ && files_[t.shard] >= 0) {
            while (copied < n) {
                const auto offset = t.file->data_start() + t.info->offset + relative + copied;
                const auto aligned = offset & ~(uint64_t(alignment)-1);
                const auto skip = size_t(offset - aligned);
                const size_t take = std::min(n-copied, chunk-skip);
                const size_t read = (skip + take + alignment-1) & ~(alignment-1);
                ssize_t got;
                do {
                    got = ::pread(files_[t.shard],buffer_,read,static_cast<off_t>(aligned));
                } while (got < 0 && errno == EINTR);
                if (got < 0 || size_t(got) < skip+take) {
                    // Unsupported geometry/filesystem. The same offset is valid through mmap.
                    ::close(files_[t.shard]);
                    files_[t.shard] = -1;
                    break;
                }
                ck(cudaMemcpy(static_cast<uint8_t*>(device)+copied,
                              static_cast<const uint8_t*>(buffer_)+skip,take,cudaMemcpyHostToDevice),
                   "upload streamed Ergo weight");
                copied += take;
            }
        }
#endif
        if (copied != n)
            ck(cudaMemcpy(static_cast<uint8_t*>(device)+copied,t.data()+relative+copied,n-copied,
                          cudaMemcpyHostToDevice),"upload mapped Ergo weight");
    }

private:
#if defined(__linux__) && defined(O_DIRECT)
    static constexpr size_t alignment = 4096, chunk = 16*MiB;
    std::vector<int> files_;
    void* buffer_{};
#endif
};

enum class ExpertUse { transient, decode, prefill };

struct PipelineLinks {
    explicit PipelineLinks(size_t count) : ready(count,-1), taken(count,-1) {}

    bool wait(size_t link, int chunk, bool published) {
        std::unique_lock lock(mu);
        const auto& marks = published ? ready : taken;
        cv.wait(lock,[&] { return failed || marks[link] >= chunk; });
        return !failed;
    }
    void mark(size_t link, int chunk, bool published) {
        {
            std::lock_guard lock(mu);
            (published ? ready : taken)[link] = chunk;
        }
        cv.notify_all();
    }
    void abort() {
        {
            std::lock_guard lock(mu);
            failed = true;
        }
        cv.notify_all();
    }

private:
    std::mutex mu;
    std::condition_variable cv;
    std::vector<int> ready, taken;
    bool failed{};
};

struct PinnedFree {
    void operator()(void* p) const { (void)cudaFreeHost(p); }
};

struct Dev {
    explicit Dev(int index) : id(index) {
        ck(cudaSetDevice(id), "select CUDA device");
        ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create CUDA stream");
    }
    ~Dev() {
        (void)cudaSetDevice(id);
        if (stream) (void)cudaStreamSynchronize(stream);
        if (shared_copy) (void)cudaStreamSynchronize(shared_copy);
        if (weight_copy) (void)cudaStreamSynchronize(weight_copy);
        if (routes_ready) (void)cudaEventDestroy(routes_ready);
        if (weights_ready) (void)cudaEventDestroy(weights_ready);
        if (weight_copy) (void)cudaStreamDestroy(weight_copy);
        for (auto graph : resident_graphs) if (graph) (void)cudaGraphExecDestroy(graph);
        if (shared_ready) (void)cudaEventDestroy(shared_ready);
        if (shared_copy) (void)cudaStreamDestroy(shared_copy);
        for (auto v : allocations) (void)cudaFree(v);
        if (blas) (void)cublasDestroy(blas);
        if (stream) (void)cudaStreamDestroy(stream);
    }
    Dev(const Dev&) = delete;
    void select() const { ck(cudaSetDevice(id), "select CUDA device"); }
    void sync() const { ck(cudaStreamSynchronize(stream), "synchronize Ergo CUDA"); }
    template <class T = uint8_t> T* alloc(size_t n) {
        if (!n) return nullptr;
        void* v = nullptr;
        ck(cudaMalloc(&v, n * sizeof(T)), "allocate Ergo device buffer");
        allocations.push_back(v);
        allocated += n * sizeof(T);
        return static_cast<T*>(v);
    }
    const uint8_t* weight(const Tensor* tensor, StartupReader& reader) {
        if (!tensor) return nullptr;
        auto* d = alloc(tensor->stored_bytes());
        reader.upload(d,*tensor,0,tensor->bytes);
        if (tensor->scales)
            reader.upload(d+tensor->bytes,*tensor->scales,0,tensor->scales->bytes);
        return d;
    }
    // Magnitude stores the original gate logits, while ordinary Ergo GGUF
    // stores the residual scale and a post-norm with the branch gate folded in.
    void gated_norm(const Tensor* norm, const Tensor* gate, bool raw, StartupReader& reader,
                    const uint8_t*& branch, const uint8_t*& residual) {
        if (!raw) {
            branch = weight(norm,reader);
            residual = weight(gate,reader);
            return;
        }
        const size_t n = norm->info->shape[0];
        std::vector<float> b(n), r(n);
        for (size_t j=0; j<n; ++j) {
            float x, gain;
            std::memcpy(&x,gate->data()+j*sizeof(float),sizeof(float));
            std::memcpy(&gain,norm->data()+j*sizeof(float),sizeof(float));
            if (!std::isfinite(x) || !std::isfinite(gain))
                throw std::runtime_error(gate->info->name+": nonfinite Ergo residual gate or norm");
            const float e = std::exp(-std::abs(x));
            const float s = (x >= 0 ? 1.f : e)/(1.f+e);
            const float softplus = std::max(x,0.f)+std::log1p(e);
            b[j] = gain*s;
            r[j] = std::sqrt(1.f+s)*std::exp(-0.5f*softplus);
        }
        auto* db = alloc(n*sizeof(float));
        auto* dr = alloc(n*sizeof(float));
        ck(cudaMemcpy(db,b.data(),n*sizeof(float),cudaMemcpyHostToDevice),"upload Ergo gated branch norm");
        ck(cudaMemcpy(dr,r.data(),n*sizeof(float),cudaMemcpyHostToDevice),"upload Ergo residual multiplier");
        branch = db;
        residual = dr;
    }
    int id;
    size_t allocated{};
    cudaStream_t stream{};
    cublasHandle_t blas{};
    std::vector<cudaGraphExec_t> resident_graphs;
    bool graph_capture_failed{};
    cudaStream_t weight_copy{};
    cudaEvent_t routes_ready{}, weights_ready{};
    std::unique_ptr<int[],PinnedFree> overlap_picks;
    cudaStream_t shared_copy{};
    cudaEvent_t shared_ready{};
    std::vector<void*> allocations;
    float *state{}, *x{}, *qkv{}, *attn{}, *score{}, *branch{}, *hidden{}, *router{}, *sum{}, *tmp{}, *scale{}, *logits{};
    float *batch_state{}, *batch_x{}, *batch_branch{}, *batch_router{}, *batch_results{}, *batch_gains{};
    float *prefill_q{}, *prefill_out{}, *prefill_scores{};
    float *projection_qkv{}, *projection_attn{}, *projection_ffn{}, *projection_scale{};
    int8_t* projection_q8{};
    float *resident_hidden{}, *resident_down{}, *resident_norm{}, *resident_scale{}, *resident_gain{};
    int8_t* resident_q8{};
    int* resident_picks{};
    const uint8_t** selected_weights{};
    std::array<const uint8_t*,resident_route_top> host_weights{};
    std::vector<int> resident_readback;
    float *group_hidden{}, *group_down{}, *group_scale{}, *rotated{}, *rht_batch_up{}, *rht_group_down{};
    int8_t* group_q8{};
    int* batch_order{};
    int group_rows{};
    bool flash_capable{};
    int *prompt_picks{}, *prompt_inverse{}, *expert_cursor{}, *tile_count{};
    iq::ExpertTile* expert_tiles{};
    float *prompt_hidden{}, *prompt_scales{};
    int8_t* prompt_q8{};
    int8_t* q8{};
    int8_t* decode_up_q8{};
    float* decode_up_scale{};
    uint8_t* stage{};
    uint8_t *cached_weights{}, *prefill_weights{};
    size_t cache_stride{}, cache_first{};
    int prefill_slots{};
    std::unique_ptr<ExpertCache> cache;
    std::unique_ptr<PrefillExpertCache> prefill_cache;
    int* token{};
    // Each pipeline worker owns a GPU and all its routing scratch and counters.
    ExpertStats stat;
    TgTimeline timeline;
    std::vector<float> logits_router, probabilities, router_rows, gains;
    std::vector<int> selected, experts, order;
    std::unique_ptr<float,PinnedFree> outbound;
};
struct Weights {
    const uint8_t *an{}, *ap{}, *ar{}, *qkv{}, *q{}, *k{}, *v{}, *ao{}, *qn{}, *kn{};
    const uint8_t *fn{}, *fp{}, *fr{}, *up{}, *down{}, *router{}, *expn{}, *sharedn{}, *route_bias{}, *prompt_bias{};
    uint8_t* resident{};
    bool indirect_decode{}; // expert IDs need a lookup in static slots or the decode LRU
    const uint8_t *rht_up{}, *rht_down{};
    __half *keys{}, *vals{};
    __half *batch_keys{}, *batch_vals{};
    int window{}, ring{};
    struct SharedProjection {
        const uint8_t *up{}, *down{}, *norm{};
    } remote_ffn;
};

const float* f32(const uint8_t* v) { return reinterpret_cast<const float*>(v); }
void mv_quantized(Dev& d, const Tensor& t, const uint8_t* w, const int8_t* q, const float* scale, float* out) {
    const int k = int(t.info->shape[0]), n = int(t.info->shape[1]);
    const iq::MvJob j{w, size_t(t.row_bytes), t.type(), k, n, 1, q, scale, out, size_t(n)};
    if (!iq::mv(&j, 1, d.stream)) throw std::runtime_error(t.info->name + ": unsupported CUDA GEMV");
}

void mv(Dev& d, const Tensor& t, const uint8_t* w, const float* x, float* out) {
    const int k = static_cast<int>(t.info->shape[0]), n = static_cast<int>(t.info->shape[1]);
    if (t.scales) {
        mxfp8_mv<1><<<(n+7)/8,256,0,d.stream>>>(w,w+t.bytes,x,out,k,n,k,n);
    } else if (t.type() == 0) {
        if (!d.blas) {
            cb(cublasCreate(&d.blas), "create cuBLAS handle");
            cb(cublasSetStream(d.blas, d.stream), "set cuBLAS stream");
            cb(cublasSetMathMode(d.blas, CUBLAS_PEDANTIC_MATH), "set exact F32 math");
        }
        constexpr float one = 1.f, zero = 0.f;
        cb(cublasSgemv(d.blas, CUBLAS_OP_T, k, n, &one, f32(w), k, x, 1, &zero, out, 1), "F32 GEMV");
    } else if (t.type() == 1) {
        convert_mv<<<(n+3)/4,128,0,d.stream>>>(reinterpret_cast<const __half*>(w), x, out, k, n);
    } else if (t.type() == 30) {
        convert_mv<<<(n+3)/4,128,0,d.stream>>>(reinterpret_cast<const uint16_t*>(w), x, out, k, n);
    } else {
        quantize<<<k/32,32,0,d.stream>>>(x, d.q8, d.scale);
        mv_quantized(d,t,w,d.q8,d.scale,out);
    }
}

void mv_mxfp8_batch(Dev& d, const Tensor& t, const uint8_t* w, const float* x, float* out,
                    int count, int x_stride, int out_stride) {
    constexpr int tile = 4;
    const int k = int(t.info->shape[0]), n = int(t.info->shape[1]);
    const int blocks=(n+7)/8, bulk=count/tile, done=bulk*tile;
    if (bulk) mxfp8_mv<tile><<<dim3(blocks,bulk),256,0,d.stream>>>(w,w+t.bytes,x,out,k,n,x_stride,out_stride);
    if (count==done) return;
    const auto* tail_x=x+size_t(done)*x_stride;
    auto* tail_out=out+size_t(done)*out_stride;
    switch (count-done) {
        case 3: mxfp8_mv<3><<<blocks,256,0,d.stream>>>(w,w+t.bytes,tail_x,tail_out,k,n,x_stride,out_stride); break;
        case 2: mxfp8_mv<2><<<blocks,256,0,d.stream>>>(w,w+t.bytes,tail_x,tail_out,k,n,x_stride,out_stride); break;
        case 1: mxfp8_mv<1><<<blocks,256,0,d.stream>>>(w,w+t.bytes,tail_x,tail_out,k,n,x_stride,out_stride); break;
        default: break;
    }
}

void mv_quant_batch(Dev& d, const Tensor& t, const uint8_t* w, const float* x, float* out,
                    int count, int x_stride, int out_stride) {
    constexpr int tile = prefill_projection_tile;
    const int k=int(t.info->shape[0]), n=int(t.info->shape[1]);
    // The Q, K, and V projections have the same input but can have different output strides.
    if (x_stride!=k) throw std::runtime_error("invalid Ergo projection input stride");
    const auto s=d.stream;
    quantize_expert_tile<<<dim3(k/32,count),32,0,s>>>(x,d.projection_q8,d.projection_scale,k,nullptr,1);
    const int bulk=count/tile, done=bulk*tile;
    iq::MvJob j{w,size_t(t.row_bytes),t.type(),k,n,tile,d.projection_q8,d.projection_scale,out,size_t(out_stride)};
    if (bulk && !iq::mv_heads(j,bulk,0,size_t(tile)*k,size_t(tile)*(k/32),size_t(tile)*out_stride,s))
        throw std::runtime_error(t.info->name + ": unsupported grouped CUDA projection");
    if (done==count) return;
    j.ncol=count-done;
    j.xq+=size_t(done)*k;
    j.xd+=size_t(done)*(k/32);
    j.y+=size_t(done)*out_stride;
    if (!iq::mv(&j,1,s)) throw std::runtime_error(t.info->name + ": unsupported CUDA projection tail");
}

__global__ void ds_swiglu(float* up, const float* gate, int width) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) {
        const float g = gate[i];
        up[i] *= g / (1.0f + expf(-g));
    }
}

// Draft V has no Q/K-style RMS normalization. The Ergo DSpark GGUFs produce
// values outside F16 range, also in the noise block, before the next residual.
__global__ void ds_kv_write(__half* keys, float* vals, const float* k, const float* v, int width, int slot) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) {
        const size_t j = size_t(slot)*width+i;
        keys[j] = __float2half_rn(k[i]);
        vals[j] = v[i];
    }
}

// Read injected prefix K/V from the ring and speculative K/V from separate scratch.
// Noise block rows never become committed cache entries.
__global__ void ds_scores(float* dst, const float* q, const __half* history, const __half* block,
                          int dim, int kv_heads, int ratio, int cap, int start, int prefix, int count) {
    const int qh = blockIdx.y, kh = qh / ratio, lane = threadIdx.x & 31;
    const int j = blockIdx.x * 8 + threadIdx.x / 32;
    if (j >= count) return;
    const auto* base = j < prefix ? history : block;
    const int slot = j < prefix ? (start+j)%cap : j-prefix;
    const auto* row = base + (size_t(slot)*kv_heads+kh)*dim;
    const auto* qr = q + qh*dim;
    float dist = 0.f;
    for (int c = lane; c < dim; c += 32) dist += qr[c]*__half2float(row[c]);
    const float s = warp_sum(dist);
    if (!lane) dst[size_t(qh)*count+j] = s * rsqrtf(float(dim));
}

__global__ void ds_values(float* dst, const float* score, const float* history, const float* block,
                          int dim, int kv_heads, int ratio, int cap, int start, int prefix, int count) {
    const int h = blockIdx.y, kh = h/ratio, c = blockIdx.x*blockDim.x+threadIdx.x;
    if (c >= dim) return;
    const float* s = score+size_t(h)*count;
    float sum = 0.f;
    for (int j = 0; j < count; ++j) {
        const auto* base = j < prefix ? history : block;
        const int slot = j < prefix ? (start+j)%cap : j-prefix;
        sum += s[j]*base[(size_t(slot)*kv_heads+kh)*dim+c];
    }
    dst[h*dim+c] = sum;
}

__global__ void ds_add_logits(float* original, const float* markov, const float* bias, int vocab) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < vocab) original[i] += markov[i]+(bias ? bias[i] : 0.f);
}

template <typename T>
__global__ void ds_confidence(float* out, const T* weight, const float* hidden, const float* markov,
                              const float* bias, int embd, int rank) {
    float sum = 0.f;
    for (int i = threadIdx.x; i < embd+rank; i += blockDim.x) {
        float w;
        if constexpr (std::is_same_v<T, __half>) w = __half2float(weight[i]);
        else if constexpr (std::is_same_v<T, uint16_t>) w = __uint_as_float(uint32_t(weight[i])<<16);
        else w = weight[i];
        sum += w * (i < embd ? hidden[i] : markov[i-embd]);
    }
    const float value = reduce256<false>(sum);
    if (!threadIdx.x) *out = 1.f/(1.f+expf(-(value+(bias ? *bias : 0.f))));
}

void gather_row(Dev& d, const Tensor& t, const uint8_t* w, int id, float* dst, int* device_id) {
    const int n = int(t.info->shape[0]), rows = int(t.info->shape[1]);
    const auto* row = w + size_t(id)*t.row_bytes;
    const auto s = d.stream;
    if (t.type() == 0) convert_row<<<(n+255)/256,256,0,s>>>(f32(row),dst,n);
    else if (t.type() == 1) convert_row<<<(n+255)/256,256,0,s>>>(reinterpret_cast<const __half*>(row),dst,n);
    else if (t.type() == 30) convert_row<<<(n+255)/256,256,0,s>>>(reinterpret_cast<const uint16_t*>(row),dst,n);
    else {
        ck(cudaMemcpyAsync(device_id,&id,sizeof id,cudaMemcpyHostToDevice,s),"upload Ergo draft token");
        if (!iq::embed_rows(t.type(),w,t.row_bytes,device_id,1,n,rows,dst,s))
            throw std::runtime_error("unsupported Ergo draft embedding tensor");
        d.sync(); // the token id on the host stack must remain valid
    }
}

struct DraftCuda {
    struct Layer {
        const uint8_t *an{}, *q{}, *k{}, *v{}, *qn{}, *kn{}, *o{}, *fn{}, *gate{}, *up{}, *down{};
        __half *keys{};
        float *vals{};
    };

    const DraftPack& p;
    Dev& d;
    const int window, ring;
    size_t bytes{};
    const uint8_t *fc{}, *enc_norm{}, *out_norm{}, *markov_row{}, *markov_head{}, *markov_bias{}, *conf{}, *conf_bias{};
    float *features{}, *injected{}, *norm{}, *state{}, *mask{}, *branch{}, *gate{}, *up{};
    float *qkv{}, *scores{}, *mix{}, *markov{}, *lm{}, *bias{}, *confidence{};
    __half *key_scratch{};
    float *value_scratch{};
    int* lookup_id{};
    std::vector<float> logits;
    std::vector<Layer> layers;

    DraftCuda(const DraftPack& pack, Dev& device, int context)
        : p(pack), d(device), window(p.capacity(context)), ring(kv_ring_rows(context,p.window)), logits(size_t(p.vocab)) {
        d.select();
        const size_t start_bytes = d.allocated;
        const int kv = p.kv_heads*p.head_dim, q = p.heads*p.head_dim, n = p.embd, b = p.block;
        const std::vector<std::filesystem::path> paths{p.path};
        StartupReader reader(paths);
        const auto weight = [&](const Tensor* t) { return d.weight(t,reader); };
        fc = weight(p.fc); enc_norm = weight(p.enc_norm); out_norm = weight(p.out_norm);
        markov_row = weight(p.markov_row); markov_head = weight(p.markov_head); markov_bias = weight(p.markov_bias);
        conf = weight(p.confidence); conf_bias = weight(p.confidence_bias);
        for (const auto& src : p.layers) {
            Layer x{weight(src.attn_norm),weight(src.q),weight(src.k),weight(src.v),weight(src.q_norm),weight(src.k_norm),
                    weight(src.out),weight(src.ffn_norm),weight(src.gate),weight(src.up),weight(src.down)};
            x.keys = d.alloc<__half>(size_t(ring)*kv);
            x.vals = d.alloc<float>(size_t(ring)*kv);
            layers.push_back(x);
        }
        features = d.alloc<float>(size_t(n)*p.taps.size());
        injected = d.alloc<float>(n); norm = d.alloc<float>(n); mask = d.alloc<float>(n);
        state = d.alloc<float>(size_t(n)*b); branch = d.alloc<float>(n);
        gate = d.alloc<float>(p.ff); up = d.alloc<float>(p.ff);
        qkv = d.alloc<float>(size_t(q+2*kv)*b); scores = d.alloc<float>(size_t(p.heads)*(window+b));
        mix = d.alloc<float>(q);
        key_scratch = d.alloc<__half>(size_t(kv)*b);
        value_scratch = d.alloc<float>(size_t(kv)*b);
        markov = d.alloc<float>(p.rank); lm = d.alloc<float>(p.vocab); bias = d.alloc<float>(p.vocab);
        confidence = d.alloc<float>(1); lookup_id = d.alloc<int>(1);
        bytes = d.allocated-start_bytes;
        if (bytes > p.reserve_bytes(context)) throw std::runtime_error("Ergo DSpark exceeded its memory plan");
    }

    void inject(const float* taps, int pos) {
        const auto s = d.stream;
        const int n = p.embd, kv = p.kv_heads*p.head_dim;
        ck(cudaMemcpyAsync(features,taps,size_t(n)*p.taps.size()*sizeof(float),cudaMemcpyHostToDevice,s),
           "upload Ergo DSpark features");
        mv(d,*p.fc,fc,features,injected);
        rms<<<1,256,0,s>>>(injected,injected,f32(enc_norm),n,p.epsilon,nullptr,nullptr,1,false);
        for (size_t il = 0; il < layers.size(); ++il) {
            const auto& a = layers[il];
            const auto& t = p.layers[il];
            mv(d,*t.k,a.k,injected,qkv);
            mv(d,*t.v,a.v,injected,qkv+kv);
            rms<<<p.kv_heads,256,0,s>>>(qkv,qkv,f32(a.kn),p.head_dim,p.epsilon,nullptr,nullptr,1,false);
            rope<<<p.kv_heads,128,0,s>>>(qkv,p.head_dim,p.head_dim,pos,p.rope_base,true);
            ds_kv_write<<<(kv+255)/256,256,0,s>>>(a.keys,a.vals,qkv,qkv+kv,kv,pos%ring);
        }
    }

    std::vector<Proposal> propose(const Tensor& shared_head, const uint8_t* head, const float* anchor,
                                  int token, int pos, int count, float min_confidence) {
        const auto s = d.stream;
        const int n = p.embd, kv = p.kv_heads*p.head_dim, qn = p.heads*p.head_dim, stride = qn+2*kv;
        const int begin = int(!p.sample_from_anchor), block = count+begin;
        ck(cudaMemcpyAsync(state,anchor,size_t(n)*sizeof(float),cudaMemcpyHostToDevice,s),"upload Ergo DSpark anchor");
        for (int j = 1; j < block; ++j)
            ck(cudaMemcpyAsync(state+size_t(j)*n,mask,size_t(n)*sizeof(float),cudaMemcpyDeviceToDevice,s),
               "initialize Ergo DSpark mask row");
        for (size_t il = 0; il < layers.size(); ++il) {
            const auto& a = layers[il];
            const auto& t = p.layers[il];
            for (int j = 0; j < block; ++j) {
                float* q = qkv+size_t(j)*stride;
                float* k = q+qn;
                float* v = k+kv;
                rms<<<1,256,0,s>>>(norm,state+size_t(j)*n,f32(a.an),n,p.epsilon,nullptr,nullptr,1,false);
                mv(d,*t.q,a.q,norm,q); mv(d,*t.k,a.k,norm,k); mv(d,*t.v,a.v,norm,v);
                rms<<<p.heads,256,0,s>>>(q,q,f32(a.qn),p.head_dim,p.epsilon,nullptr,nullptr,1,false);
                rms<<<p.kv_heads,256,0,s>>>(k,k,f32(a.kn),p.head_dim,p.epsilon,nullptr,nullptr,1,false);
                rope<<<p.heads,128,0,s>>>(q,p.head_dim,p.head_dim,pos+j,p.rope_base,true);
                rope<<<p.kv_heads,128,0,s>>>(k,p.head_dim,p.head_dim,pos+j,p.rope_base,true);
                ds_kv_write<<<(kv+255)/256,256,0,s>>>(key_scratch,value_scratch,k,v,kv,j);
            }
            for (int j = 0; j < block; ++j) {
                const int low = std::max(0,pos+j+1-window), start = std::min(low,pos), prefix = pos-start;
                const int first_in_block = low-start, span = prefix+block-first_in_block;
                const int ratio = p.heads/p.kv_heads;
                ds_scores<<<dim3((span+7)/8,p.heads),256,0,s>>>(scores,qkv+size_t(j)*stride,a.keys,
                           key_scratch+size_t(first_in_block)*kv,p.head_dim,p.kv_heads,ratio,ring,start,prefix,span);
                softmax<<<p.heads,256,0,s>>>(scores,span);
                ds_values<<<dim3((p.head_dim+127)/128,p.heads),128,0,s>>>(mix,scores,a.vals,
                           value_scratch+size_t(first_in_block)*kv,p.head_dim,p.kv_heads,ratio,ring,start,prefix,span);
                mv(d,*t.out,a.o,mix,branch);
                float* x = state+size_t(j)*n;
                add<<<(n+255)/256,256,0,s>>>(x,branch,n);
                rms<<<1,256,0,s>>>(norm,x,f32(a.fn),n,p.epsilon,nullptr,nullptr,1,false);
                mv(d,*t.gate,a.gate,norm,gate); mv(d,*t.up,a.up,norm,up);
                ds_swiglu<<<(p.ff+255)/256,256,0,s>>>(up,gate,p.ff);
                mv(d,*t.down,a.down,up,branch);
                add<<<(n+255)/256,256,0,s>>>(x,branch,n);
            }
        }
        std::vector<Proposal> result;
        for (int j = begin; j < block; ++j) {
            rms<<<1,256,0,s>>>(norm,state+size_t(j)*n,f32(out_norm),n,p.epsilon,nullptr,nullptr,1,false);
            mv(d,shared_head,head,norm,lm);
            gather_row(d,*p.markov_row,markov_row,token,markov,lookup_id);
            mv(d,*p.markov_head,markov_head,markov,bias);
            ds_add_logits<<<(p.vocab+255)/256,256,0,s>>>(lm,bias,f32(markov_bias),p.vocab);
            float conf_value = 1.0f;
            if (conf) {
                if (p.confidence->type() == 30)
                    ds_confidence<<<1,256,0,s>>>(confidence,reinterpret_cast<const uint16_t*>(conf),norm,markov,
                                                f32(conf_bias),n,p.rank);
                else if (p.confidence->type() == 1)
                    ds_confidence<<<1,256,0,s>>>(confidence,reinterpret_cast<const __half*>(conf),norm,markov,
                                                f32(conf_bias),n,p.rank);
                else ds_confidence<<<1,256,0,s>>>(confidence,f32(conf),norm,markov,f32(conf_bias),n,p.rank);
                ck(cudaMemcpyAsync(&conf_value,confidence,sizeof(float),cudaMemcpyDeviceToHost,s),
                   "download Ergo DSpark confidence");
            }
            ck(cudaMemcpyAsync(logits.data(),lm,logits.size()*sizeof(float),cudaMemcpyDeviceToHost,s),
               "download Ergo DSpark scores");
            ck(cudaPeekAtLastError(),"launch Ergo DSpark graphs");
            d.sync();
            const auto top = std::max_element(logits.begin(),logits.end(),[](float a,float b) {
                return (std::isfinite(a) ? a : -INFINITY) < (std::isfinite(b) ? b : -INFINITY);
            });
            if (top == logits.end() || !std::isfinite(*top) || !std::isfinite(conf_value) ||
                conf_value < min_confidence) break;
            token = int(top-logits.begin());
            result.push_back({token,conf_value});
        }
        return result;
    }
};

float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }
} // namespace

std::vector<uint64_t> cuda_budgets() {
    int n = 0;
    ck(cudaGetDeviceCount(&n), "enumerate Ergo CUDA devices");
    std::vector<uint64_t> result;
    for (int i = 0; i < n; ++i) {
        ck(cudaSetDevice(i), "query CUDA device");
        size_t free = 0, total = 0;
        ck(cudaMemGetInfo(&free, &total), "query free VRAM");
        result.push_back(free);
    }
    return result;
}

std::vector<std::string> tg_split_device_keys() {
    int n = 0;
    ck(cudaGetDeviceCount(&n),"count Ergo CUDA devices");
    std::vector<std::string> result;
    for (int i=0;i<n;++i) {
        cudaDeviceProp p{};
        char pci[32]{};
        ck(cudaGetDeviceProperties(&p,i),"query Ergo CUDA identity");
        ck(cudaDeviceGetPCIBusId(pci,sizeof pci,i),"query Ergo PCI identity");
        std::string key;
        constexpr char hex[]="0123456789abcdef";
        for (char c : p.uuid.bytes) {
            const auto v=static_cast<unsigned char>(c);
            key+=hex[v>>4]; key+=hex[v&15];
        }
        key+='@';
        for (char c : std::string_view(pci)) key+=char(c>='A' && c<='F' ? c+('a'-'A') : c);
        result.push_back(std::move(key));
    }
    return result;
}

struct Model::Impl {
    const Pack& p;
    int ctx, batch, batch_pos{}, batch_size{};
    Placement layout;
    std::vector<std::unique_ptr<Dev>> dev;
    std::vector<Weights> w;
    std::vector<std::vector<int>> resident_slot;
    const uint8_t *emb{}, *out_norm{}, *out{};
    float* transfer{};
    float* tail_states{};
    std::vector<bool> peer;
    bool pipeline{};
    ExpertProfile* profile;
    PrefillAttention prefill_attention;
    PrefillExperts prefill_experts;
    PrefillMxfp8 prefill_mxfp8;
    bool learning{}, decode{}, decode_up_reuse{true};
    const unsigned tg_profile_every;
    uint64_t tg_steps{};
    const int kv_split_min{tg_kv_min("MAYA_ERGO_TG_KV_SPLIT_MIN")};
    const int kv_tile_min{tg_kv_min("MAYA_ERGO_TG_KV_TILE_MIN")};
    const bool graphs_requested{requested("MAYA_ERGO_TG_GRAPHS")};
    const bool load_overlap{requested("MAYA_ERGO_TG_LOAD_OVERLAP")};
    std::unique_ptr<Dev> shared_worker;
    size_t shared_ffn_weight_bytes{};
    std::unique_ptr<float,PinnedFree> shared_input, shared_output;
    const bool check_prompt_routes{prefill_gpu_router_mode()=="check"};
    const bool gpu_router{decode_gpu_router_enabled()};
    const bool quant_projections{enabled("MAYA_ERGO_PREFILL_PROJECTIONS")};
    static constexpr size_t split_limit=256;
    TgSplitTrace split_trace;
    bool capture_token{};
    std::vector<int> batch_routes;
    std::unique_ptr<int[],PinnedFree> pinned_routes;
    int* route_history() { return pinned_routes ? pinned_routes.get() : batch_routes.data(); }
    std::unique_ptr<DraftCuda> draft;
    std::vector<int> capture_at;
    std::vector<float> tap_rows, anchor_row;
    size_t tap_width{};
    const bool fast_target_decode;

    Impl(const Pack& pack, int context, uint64_t reserve, const std::vector<int>& split, const DraftPack* draft_pack,
         int width_batch, ExpertProfile* expert_profile, int cache_slots, int prefill_cache_slots,
         PrefillAttention attention, bool provision_pipeline, PrefillExperts expert_mode, PrefillMxfp8 mx_mode,
         bool profile_residency, bool record_split, bool batch_draft_verification)
        : p(pack), ctx(context), batch(std::min(context,width_batch)),
          layout(place(p, ctx, budgets_for_draft(cuda_budgets(),draft_pack,ctx), reserve, split, batch, cache_slots,
                       attention!=PrefillAttention::reference,expert_mode==PrefillExperts::grouped,mx_mode==PrefillMxfp8::grouped)),
          w(p.layers.size()), resident_slot(w.size()), peer(layout.devices.size(), false),
          profile(expert_profile), prefill_attention(attention), prefill_experts(expert_mode), prefill_mxfp8(mx_mode),
          learning(profile && profile->learning()),
          tg_profile_every([&] { const unsigned n=tg_sample_interval(); return !n && record_split ? 8u : n; }()),
          fast_target_decode(!draft_pack || !batch_draft_verification) {
        if (profile_residency && profile) profile->redistribute(layout);
        const auto remote=SharedFfnConfig::from_env();
        remote.validate_routes(p,layout,prefill_cache_slots,draft_pack!=nullptr);
        if (record_split) {
            split_trace.context=ctx;
            split_trace.device_keys=tg_split_device_keys();
            split_trace.layers.resize(w.size());
            split_trace.edge_ms.resize(layout.devices.size());
            split_trace.routes.resize(split_limit*w.size()*size_t(p.top_k),-1);
        }
        const int q = p.heads * p.head_dim, kv = p.kv_heads * p.head_dim;
        const int wide = std::max({p.embd, p.dense_ff, p.expert_ff, p.shared_ff, q});
        if (batch>1 && learning) {
            const size_t entries=w.size()*batch*p.top_k;
            if (prefill_gpu_router_requested()) {
                int* host=nullptr;
                ck(cudaMallocHost(reinterpret_cast<void**>(&host),entries*sizeof(int)),"allocate Ergo profile routes");
                pinned_routes.reset(host);
            } else batch_routes.resize(entries);
        }
        StartupReader reader(p.paths);
        for (size_t i = 0; i < layout.devices.size(); ++i) {
            auto d = std::make_unique<Dev>(int(i));
            d->logits_router.resize(size_t(p.experts));
            d->probabilities.resize(size_t(p.experts));
            d->selected.resize(size_t(p.experts));
            const auto& a = layout.devices[i];
            if (tg_profile_every)
                d->timeline.provision(4+(a.end-a.begin)*(6+2*size_t(p.top_k)));
            bool global=false;
            for (size_t l = a.begin; l < a.end; ++l) global |= !p.layers[l].swa;
            const int max_cap=global ? ctx : std::min(p.window,ctx);
            d->state = d->alloc<float>(size_t(p.embd));
            d->x = d->alloc<float>(size_t(p.embd));
            d->qkv = d->alloc<float>(size_t(q + 2 * kv));
            d->attn = d->alloc<float>(size_t(q));
            const size_t score_work=size_t(p.heads)*max_cap;
            const size_t tiled_work=global && fast_target_decode && kv_tile_min && max_cap>=kv_tile_min &&
                                    supports_tiled_attention()
                                            ? tiled_attention_workspace(p.heads,max_cap) : 0;
            d->score=d->alloc<float>(std::max(score_work,tiled_work));
            if (graphs_requested && fast_target_decode) d->resident_graphs.resize(a.end-a.begin);
            d->branch = d->alloc<float>(size_t(p.embd));
            d->hidden = d->alloc<float>(size_t(wide));
            d->router = d->alloc<float>(size_t(p.experts));
            d->sum = d->alloc<float>(size_t(p.embd));
            d->tmp = d->alloc<float>(size_t(p.embd));
            if (p.uses_rht256) d->rotated = d->alloc<float>(std::max(p.embd,p.expert_ff));
            if (batch > 1) {
                const size_t rows = size_t(batch)*p.embd;
                d->batch_state = d->alloc<float>(rows);
                d->batch_x = d->alloc<float>(rows);
                d->batch_branch = d->alloc<float>(rows);
                d->router_rows.resize(size_t(batch)*p.experts);
                d->experts.resize(size_t(batch)*p.top_k);
                d->gains.resize(d->experts.size());
                d->order.resize(d->experts.size());
                d->batch_router = d->alloc<float>(d->router_rows.size());
                d->batch_results = d->alloc<float>(rows*p.top_k);
                d->batch_gains = d->alloc<float>(d->gains.size());
                d->group_rows = a.prefill_expert_rows;
                if (d->group_rows) {
                    const size_t nr = d->group_rows, quant = prefill_expert_quant_width(p);
                    d->batch_order = d->alloc<int>(d->order.size());
                    d->group_q8 = d->alloc<int8_t>(nr*quant);
                    d->group_scale = d->alloc<float>(nr*(quant/32));
                    d->group_hidden = d->alloc<float>(nr*p.expert_ff);
                    d->group_down = d->alloc<float>(nr*p.embd);
                    if (p.uses_rht256) {
                        d->rht_batch_up = d->alloc<float>(rows);
                        d->rht_group_down = d->alloc<float>(nr*p.expert_ff);
                    }
                }
                if (a.prefill_router) {
                    const size_t pairs=size_t(batch)*p.top_k, width=prefill_expert_quant_width(p);
                    d->prompt_picks=d->alloc<int>(pairs);
                    d->prompt_inverse=d->alloc<int>(pairs);
                    d->expert_cursor=d->alloc<int>(p.experts);
                    d->tile_count=d->alloc<int>(1);
                    d->expert_tiles=d->alloc<iq::ExpertTile>((pairs+7)/8+p.experts);
                    d->prompt_hidden=d->alloc<float>(pairs*p.expert_ff);
                    d->prompt_q8=d->alloc<int8_t>(pairs*width);
                    d->prompt_scales=d->alloc<float>(pairs*(width/32));
                }
                const int quant_ffn = quant_projections ? a.prefill_quant_ffn : 0;
                const int ffn = std::max(a.prefill_mxfp8_ffn,quant_ffn);
                if (ffn) {
                    d->projection_qkv = d->alloc<float>(size_t(batch)*(q+2*kv));
                    d->projection_attn = d->alloc<float>(size_t(batch)*q);
                    d->projection_ffn = d->alloc<float>(size_t(batch)*ffn);
                }
                if (quant_ffn) {
                    const int width=std::max({p.embd,q,quant_ffn});
                    d->projection_q8=d->alloc<int8_t>(size_t(batch)*width);
                    d->projection_scale=d->alloc<float>(size_t(batch)*(width/32));
                }
                if (attention!=PrefillAttention::reference) {
                    cudaFuncAttributes attr{};
                    ck(cudaFuncGetAttributes(&attr,prefill::detail::flash_tile),"query Ergo prefill tile support");
                    d->flash_capable=attr.binaryVersion>=80 && attr.ptxVersion>=80;
                    d->prefill_q = d->alloc<float>(size_t(batch)*q);
                    d->prefill_out = d->alloc<float>(size_t(batch)*q);
                    d->prefill_scores = d->alloc<float>(prefill_attention_scores(batch,p.heads,max_cap,p.window));
                }
            }
            int quant_width = wide;
            if (draft_pack && i+1 == layout.devices.size())
                quant_width = std::max({wide,draft_pack->ff,draft_pack->rank,
                                        int(draft_pack->embd*draft_pack->taps.size()),
                                        draft_pack->heads*draft_pack->head_dim});
            d->q8 = d->alloc<int8_t>(size_t(quant_width));
            d->scale = d->alloc<float>(size_t((quant_width + 31)/32));
            if (a.staging && p.top_k>1) {
                d->decode_up_q8 = d->alloc<int8_t>(p.embd);
                d->decode_up_scale = d->alloc<float>(size_t((p.embd+31)/32));
            }
            d->stage = d->alloc(a.staging);
            if (a.cache_slots) {
                d->cache_first = a.begin;
                d->cache_stride = a.staging;
                d->cached_weights = d->alloc(a.expert_cache);
                d->prefill_slots = prefill_cache_share(a.cache_slots,prefill_cache_slots);
                const int decode_slots = a.cache_slots-d->prefill_slots;
                const size_t keys = (a.end-a.begin)*p.experts;
                if (decode_slots) d->cache = std::make_unique<ExpertCache>(decode_slots,keys);
                if (d->prefill_slots) {
                    d->prefill_weights = d->cached_weights+size_t(decode_slots)*d->cache_stride;
                    d->prefill_cache = std::make_unique<PrefillExpertCache>(d->prefill_slots,keys);
                }
            }
            if (i == 0) { emb = d->weight(p.embedding,reader); d->token = d->alloc<int>(1); }
            if (i+1 == layout.devices.size()) {
                out = d->weight(p.output,reader); out_norm = d->weight(p.output_norm,reader);
                d->logits = d->alloc<float>(size_t(p.vocab));
                tail_states = d->alloc<float>(size_t(tail_state_rows(ctx))*p.embd);
            }
            if (i != 0) {
                int access = 0;
                ck(cudaDeviceCanAccessPeer(&access, int(i), int(i-1)), "check CUDA peer path");
                if (access) {
                    const auto e = cudaDeviceEnablePeerAccess(int(i-1), 0);
                    if (e == cudaErrorPeerAccessAlreadyEnabled) (void)cudaGetLastError();
                    else ck(e, "enable CUDA peer path");
                    peer[i] = true;
                }
            }
            std::cout << "NOTE Ergo GPU " << i << " layers " << a.begin << '-' << a.end - 1
                      << ", uploading " << double(a.fixed+a.resident)/GiB << " GiB of weights, KV "
                      << double(a.kv)/MiB << " MiB" << std::endl;
            for (size_t l = a.begin; l < a.end; ++l) {
                const auto& t = p.layers[l];
                auto& z = w[l];
                z.an = d->weight(t.attn_norm,reader);
                d->gated_norm(t.attn_post,t.attn_resid,t.raw_attn_gate,reader,z.ap,z.ar);
                z.qkv = d->weight(t.qkv,reader); z.q = d->weight(t.q,reader); z.k = d->weight(t.k,reader); z.v = d->weight(t.v,reader);
                z.ao = d->weight(t.attn_out,reader); z.qn = d->weight(t.q_norm,reader); z.kn = d->weight(t.k_norm,reader);
                z.fn = d->weight(t.ffn_norm,reader);
                d->gated_norm(t.ffn_post,t.ffn_resid,t.raw_ffn_gate,reader,z.fp,z.fr);
                z.up = d->weight(t.up,reader); z.down = d->weight(t.down,reader); z.router = d->weight(t.router,reader);
                z.expn = d->weight(t.exp_norm,reader); z.sharedn = d->weight(t.shared_norm,reader);
                z.window = t.swa ? std::min(ctx, p.window) : ctx;
                z.ring = kv_ring_rows(ctx,z.window);
                z.keys = d->alloc<__half>(size_t(z.ring)*kv); z.vals = d->alloc<__half>(size_t(z.ring)*kv);
                if (batch > 1) {
                    z.batch_keys = d->alloc<__half>(size_t(batch)*kv);
                    z.batch_vals = d->alloc<__half>(size_t(batch)*kv);
                }
                const auto slots = layout.residents[l];
                z.resident = d->alloc(size_t(slots) * t.expert_bytes);
                if (!t.router) continue;
                const bool supported=prefill_gpu_layer(t,p.top_k);
                const bool fully_resident=slots==t.experts;
                const bool decode_routes=gpu_router && fast_target_decode &&
                    decode_gpu_layer(t,p.top_k,slots,a.cache_slots-d->prefill_slots);
                z.indirect_decode=decode_routes && !fully_resident;
                if (supported && fully_resident && d->prompt_picks) z.prompt_bias=d->weight(t.bias,reader);
                if (decode_routes) {
                    if (z.indirect_decode && !d->selected_weights) {
                        d->selected_weights=d->alloc<const uint8_t*>(p.top_k);
                        if (load_overlap) {
                            ck(cudaStreamCreateWithFlags(&d->weight_copy,cudaStreamNonBlocking),"create Ergo expert copy stream");
                            ck(cudaEventCreateWithFlags(&d->routes_ready,cudaEventDisableTiming),"create Ergo routes event");
                            ck(cudaEventCreateWithFlags(&d->weights_ready,cudaEventDisableTiming),"create Ergo weights event");
                            int* host=nullptr;
                            ck(cudaMallocHost(&host,p.top_k*sizeof(int)),"allocate Ergo route readback");
                            d->overlap_picks.reset(host);
                        }
                    }
                    z.route_bias=z.prompt_bias ? z.prompt_bias : d->weight(t.bias,reader);
                    if (!d->resident_picks) {
                        const size_t top=p.top_k;
                        d->resident_picks=d->alloc<int>((a.end-a.begin)*top);
                        if (learning || record_split) d->resident_readback.resize((a.end-a.begin)*top);
                        d->resident_gain=d->alloc<float>(top);
                        d->resident_hidden=d->alloc<float>(top*p.expert_ff);
                        d->resident_down=d->alloc<float>(top*p.embd);
                        d->resident_norm=d->alloc<float>(top*p.embd);
                        d->resident_q8=d->alloc<int8_t>(top*p.expert_ff);
                        d->resident_scale=d->alloc<float>(top*(p.expert_ff/32));
                    }
                }
                const auto upload_signs = [&](const Tensor* t) -> const uint8_t* {
                    if (t->basis_signs.empty()) return nullptr;
                    auto* signs = d->alloc(t->basis_signs.size());
                    ck(cudaMemcpy(signs,t->basis_signs.data(),t->basis_signs.size(),cudaMemcpyHostToDevice),
                       "upload Ergo RHT256 signs");
                    return signs;
                };
                z.rht_up = upload_signs(t.up_exps);
                z.rht_down = upload_signs(t.down_exps);
                resident_slot[l].assign(size_t(t.experts),-1);
                std::vector<int> owned;
                if (profile && profile->loaded()) {
                    owned = profile->ranked(l,slots);
                    std::sort(owned.begin(),owned.end()); // read the shard sequentially during startup
                } else {
                    owned.resize(size_t(slots));
                    std::iota(owned.begin(),owned.end(),0);
                }
                for (int slot = 0; slot < slots; ++slot) {
                    const int e = owned[slot];
                    resident_slot[l][e] = slot;
                    auto* pair = z.resident + size_t(slot)*t.expert_bytes;
                    const size_t up = t.up_exps->expert_bytes(), down = t.down_exps->expert_bytes();
                    reader.upload(pair,*t.up_exps,size_t(e)*up,up);
                    reader.upload(pair+up,*t.down_exps,size_t(e)*down,down);
                }
            }
            dev.push_back(std::move(d));
        }
        if (remote.gpu>=0) configure_shared_ffn(remote,reader);
        if (draft_pack) {
            draft = std::make_unique<DraftCuda>(*draft_pack,*dev.back(),ctx);
            capture_at.assign(p.layers.size(),-1);
            for (size_t i = 0; i < draft_pack->taps.size(); ++i)
                capture_at[size_t(draft_pack->taps[i])] = int(i);
            tap_width = size_t(p.embd)*draft_pack->taps.size();
            tap_rows.resize(size_t(batch)*tap_width);
            anchor_row.resize(size_t(p.embd));
            copy_embedding(draft_pack->mask_token);
            auto& d = *dev.back();
            d.select();
            ck(cudaMemcpy(draft->mask,anchor_row.data(),size_t(p.embd)*sizeof(float),cudaMemcpyHostToDevice),
               "upload Ergo DSpark mask embedding");
            std::cout << "NOTE Ergo DSpark loaded on GPU " << d.id
                      << " (window " << draft->window << ", block " << draft_pack->block << ")" << std::endl;
        }
        const size_t bytes = sizeof(float)*size_t(p.embd)*batch;
        pipeline = provision_pipeline && dev.size()>1 && batch>1;
        if (pipeline) {
            for (size_t i = 1; i < dev.size(); ++i) {
                if (peer[i]) continue;
                float* host = nullptr;
                ck(cudaMallocHost(reinterpret_cast<void**>(&host),bytes),"allocate Ergo pipeline link");
                dev[i-1]->outbound.reset(host);
            }
        }
        if (dev.size() > 1)
            ck(cudaMallocHost(reinterpret_cast<void**>(&transfer),bytes),"allocate pinned activation");
    }
    ~Impl() {
        if (shared_worker) {
            for (auto& owner : dev) {
                if (!owner->shared_copy || cudaSetDevice(owner->id)!=cudaSuccess) continue;
                (void)cudaStreamSynchronize(owner->stream);
                (void)cudaStreamSynchronize(owner->shared_copy);
            }
            if (cudaSetDevice(shared_worker->id)==cudaSuccess)
                (void)cudaStreamSynchronize(shared_worker->stream);
        }
        if (transfer) (void)cudaFreeHost(transfer);
    }

    bool supports_tiled_attention() const {
        return p.head_dim==tg_head_width && p.heads/p.kv_heads<=8 && ctx<=tg_tiled_max_context;
    }

    void configure_shared_ffn(const SharedFfnConfig& remote,StartupReader& reader) {
        size_t bytes=0;
        int widest=p.embd;
        for (int l : remote.layers) {
            const auto& t=p.layers[l];
            bytes+=t.up->stored_bytes()+t.down->stored_bytes()+t.shared_norm->stored_bytes();
            widest=std::max(widest,int(t.up->info->shape[1]));
        }
        shared_ffn_weight_bytes=bytes;
        shared_worker=std::make_unique<Dev>(remote.gpu);
        size_t free{}, total{};
        ck(cudaMemGetInfo(&free,&total),"query free Ergo shared FFN memory");
        bytes=remote.workspace(p); // already reserved before the static expert slots were assigned
        if (free<bytes) throw std::runtime_error("insufficient free VRAM for Ergo remote shared FFN");
        shared_worker->x=shared_worker->alloc<float>(p.embd);
        shared_worker->branch=shared_worker->alloc<float>(p.embd);
        shared_worker->hidden=shared_worker->alloc<float>(widest);
        shared_worker->q8=shared_worker->alloc<int8_t>(widest);
        shared_worker->scale=shared_worker->alloc<float>((widest+31)/32);
        for (int l : remote.layers) {
            shared_worker->select();
            const auto& t=p.layers[l];
            w[l].remote_ffn={shared_worker->weight(t.up,reader),shared_worker->weight(t.down,reader),
                             shared_worker->weight(t.shared_norm,reader)};
            auto& owner=*dev[layout.owner[l]];
            if (!owner.shared_copy) {
                owner.select();
                ck(cudaStreamCreateWithFlags(&owner.shared_copy,cudaStreamNonBlocking),"create Ergo FFN copy stream");
                ck(cudaEventCreateWithFlags(&owner.shared_ready,cudaEventDisableTiming),"create Ergo FFN event");
            }
        }
        float* host=nullptr;
        ck(cudaMallocHost(reinterpret_cast<void**>(&host),size_t(p.embd)*sizeof(float)),"allocate Ergo FFN input");
        shared_input.reset(host);
        ck(cudaMallocHost(reinterpret_cast<void**>(&host),size_t(p.embd)*sizeof(float)),"allocate Ergo FFN output");
        shared_output.reset(host);
        std::cout << "NOTE Ergo remote shared FFN GPU " << remote.gpu << ", "
                  << remote.layers.size() << " layers, " << bytes/MiB << " MiB" << std::endl;
    }

    void embed(Dev& d, int token, float* dst) const {
        const int n = p.embd;
        const auto* row = emb + size_t(token)*p.embedding->row_bytes;
        if (p.embedding->scales) {
            const auto* scales=emb+p.embedding->bytes+size_t(token)*(n/32);
            mxfp8_row<<<(n+255)/256,256,0,d.stream>>>(row,scales,dst,n);
            return;
        }
        switch (p.embedding->type()) {
            case 0: convert_row<<<(n+255)/256,256,0,d.stream>>>(f32(row),dst,n); return;
            case 1: convert_row<<<(n+255)/256,256,0,d.stream>>>(reinterpret_cast<const __half*>(row),dst,n); return;
            case 30: convert_row<<<(n+255)/256,256,0,d.stream>>>(reinterpret_cast<const uint16_t*>(row),dst,n); return;
            default:
                ck(cudaMemcpyAsync(d.token, &token, sizeof(token), cudaMemcpyHostToDevice, d.stream), "upload token ID");
                if (!iq::embed_rows(p.embedding->type(), emb, p.embedding->row_bytes, d.token, 1, n, p.vocab,
                                    dst, d.stream)) throw std::runtime_error("unsupported Ergo embedding format");
                d.sync(); // host token lives only until this function returns
        }
    }

    void copy_embedding(int token) {
        auto& d = *dev.front();
        d.select();
        embed(d,token,d.state);
        ck(cudaMemcpyAsync(anchor_row.data(),d.state,anchor_row.size()*sizeof(float),cudaMemcpyDeviceToHost,d.stream),
           "read shared Ergo embedding");
        d.sync();
    }

    std::vector<Proposal> propose(int anchor, int pos, int count, float min_confidence) {
        if (!draft || anchor < 0 || anchor >= p.vocab || pos < 1 || pos >= ctx || count < 1) return {};
        count = std::min({count,draft->p.max_draft(),ctx-pos-int(!draft->p.sample_from_anchor)});
        if (count < 1) return {};
        copy_embedding(anchor);
        dev.back()->select();
        return draft->propose(*p.output,out,anchor_row.data(),anchor,pos,count,min_confidence);
    }

    template <bool Pending>
    void layer_qkv(Dev& d, size_t l, int pos, const float* state, float* x,
                   std::ostream* trace, int begin, float* batch_q = nullptr) {
        const int n = p.embd, qn = p.heads * p.head_dim, kv = p.kv_heads * p.head_dim;
        const auto& t = p.layers[l];
        const auto& z = w[l];
        const auto s = d.stream;
        float* q = d.qkv; float* k = q + qn; float* v = k + kv;
        float* norm_q = batch_q ? batch_q : q;
        rms<<<1,256,0,s>>>(x,state,f32(z.an),n,p.epsilon,nullptr,nullptr,1,false);
        if (t.qkv) mv(d,*t.qkv,z.qkv,x,q);
        else { mv(d,*t.q,z.q,x,q); mv(d,*t.k,z.k,x,k); mv(d,*t.v,z.v,x,v); }
        finish_qkv<Pending>(d,l,pos,q,k,v,norm_q,trace,begin);
    }

    template <bool Pending>
    void finish_qkv(Dev& d, size_t l, int pos, const float* q, float* k, const float* v, float* norm_q,
                    std::ostream* trace, int begin) {
        const auto& t = p.layers[l];
        const auto& z = w[l];
        const auto s = d.stream;
        const int qn = p.heads*p.head_dim, kv = p.kv_heads*p.head_dim;
        rms<<<p.heads,256,0,s>>>(norm_q,q,f32(z.qn),p.head_dim,p.epsilon,nullptr,nullptr,1,false);
        rms<<<p.kv_heads,256,0,s>>>(k,k,f32(z.kn),p.head_dim,p.epsilon,nullptr,nullptr,1,false);
        if (t.swa) {
            rope<<<p.heads,128,0,s>>>(norm_q,p.head_dim,p.rope_dim,pos,p.rope_base);
            rope<<<p.kv_heads,128,0,s>>>(k,p.head_dim,p.rope_dim,pos,p.rope_base);
        }
        if (trace) {
            trace_row(d,*trace,pos,l,"q",norm_q,qn);
            trace_row(d,*trace,pos,l,"k",k,kv);
        }
        kv_write<<<(kv+255)/256,256,0,s>>>(Pending ? z.batch_keys : z.keys,Pending ? z.batch_vals : z.vals,
                                           k,v,kv,Pending ? pos-begin : pos%z.ring);
    }

    template <bool Pending>
    void layer_prefix(Dev& d, size_t l, int pos, float* state, float* x, float* branch, float* router,
                      std::ostream* trace, int begin = 0) {
        layer_attention<Pending>(d,l,pos,state,x,trace,begin);
        layer_tail(d,l,d.attn,state,x,branch,router);
    }

    template <bool Pending>
    void layer_attention(Dev& d, size_t l, int pos, const float* state, float* x,
                         std::ostream* trace, int begin=0) {
        layer_qkv<Pending>(d,l,pos,state,x,trace,begin);
        d.timeline.mark(TgPhase::attention_kv,d.stream);
        layer_mix<Pending>(d,l,pos,d.qkv,d.attn,begin);
        d.timeline.mark(TgPhase::attention_out,d.stream);
    }

    template <bool Pending>
    void layer_mix(Dev& d, size_t l, int pos, const float* q, float* attn, int begin) {
        const auto& z = w[l];
        const auto s = d.stream;
        const int count = std::min(pos + 1, z.window), start = pos + 1 - count;
        const int ratio = p.heads / p.kv_heads;
        if constexpr (!Pending) {
            if (kv_tile_min && decode && fast_target_decode && !p.layers[l].swa && count>=kv_tile_min &&
                supports_tiled_attention()) {
                const int tiles=(count+tg_tile-1)/tg_tile;
                tiled_attention_partials<<<dim3(tiles,p.kv_heads),256,0,s>>>(d.score,q,z.keys,z.vals,count,
                                                                          p.heads,p.kv_heads,ratio);
                tiled_attention_merge<<<p.heads,256,size_t(tiles)*sizeof(float),s>>>(attn,d.score,p.heads,tiles);
                ++d.stat.tg_kv_tiled;
                return;
            }
            if (kv_split_min && decode && fast_target_decode && !p.layers[l].swa && p.head_dim==128 &&
                count>=kv_split_min) {
                scores<false,true><<<dim3((count+7)/8,p.heads),256,0,s>>>(d.score,q,z.keys,p.head_dim,p.kv_heads,
                                                                           ratio,z.ring,start,count);
                softmax_mix_global<<<p.heads,256,0,s>>>(attn,d.score,z.vals,count,p.kv_heads,ratio);
                ++d.stat.tg_kv_split;
                return;
            }
        }
        scores<Pending><<<dim3((count+7)/8,p.heads),256,0,s>>>(d.score,q,z.keys,p.head_dim,p.kv_heads,
                                                            ratio,z.ring,start,count,z.batch_keys,begin);
        softmax<<<p.heads,256,0,s>>>(d.score,count);
        mix_values<Pending><<<dim3((p.head_dim+127)/128,p.heads),128,0,s>>>(attn,d.score,z.vals,p.head_dim,p.kv_heads,
                                                                        ratio,z.ring,start,count,z.batch_vals,begin);
    }

    void ffn_input(Dev& d, const Layer& t, const Weights& z, const float* attn,
                   float* state, float* x, float* branch) {
        const auto s=d.stream;
        const int n=p.embd;
        mv(d,*t.attn_out,z.ao,attn,branch);
        rms<<<1,256,0,s>>>(state,branch,f32(z.ap),n,p.epsilon,state,f32(z.ar),1,false);
        rms<<<1,256,0,s>>>(x,state,f32(z.fn),n,p.epsilon,nullptr,nullptr,1,false);
        d.timeline.mark(TgPhase::dense_ffn,s);
    }

    void shared_ffn(Dev& d, const Layer& t, const Weights::SharedProjection& weights,
                    const float* x,float* branch) {
        const auto s=d.stream;
        const int ff=int(t.up->info->shape[1]);
        mv(d,*t.up,weights.up,x,d.hidden);
        relu_sq<<<(ff+255)/256,256,0,s>>>(d.hidden,ff);
        mv(d,*t.down,weights.down,d.hidden,branch);
        if (weights.norm) rms<<<1,256,0,s>>>(branch,branch,f32(weights.norm),p.embd,p.epsilon,nullptr,nullptr,1,false);
    }

    void layer_tail(Dev& d, size_t l, const float* attn, float* state, float* x, float* branch, float* router) {
        const auto& t=p.layers[l];
        const auto& z=w[l];
        ffn_input(d,t,z,attn,state,x,branch);
        shared_ffn(d,t,{z.up,z.down,z.sharedn},x,branch);
        if (t.router) mv(d,*t.router,z.router,x,router);
        else rms<<<1,256,0,d.stream>>>(state,branch,f32(z.fp),p.embd,p.epsilon,state,f32(z.fr),1,false);
    }

    bool can_route_on_gpu(const Weights& z, std::ostream* trace) const {
        return z.route_bias && decode && decode_up_reuse && !trace;
    }

    void select_decode_routes(Dev& d,const Layer& t,const Weights& z,size_t l) {
        auto* picks=d.resident_picks+(l-layout.devices[d.id].begin)*p.top_k;
        select_resident_experts<<<1,resident_route_experts,0,d.stream>>>(d.router,f32(z.route_bias),t.experts,
                p.expert_normalize,p.expert_scale,picks,d.resident_gain);
    }

    void upload_selected_weights(Dev& d,const Layer& t,const Weights& z,size_t l,
                                 const int* ids,cudaStream_t stream) {
        for (int j=0;j<p.top_k;++j)
            d.host_weights[j]=expert_weights(d,t,z,l,ids[j],1,ExpertUse::decode,stream);
        ck(cudaMemcpyAsync(d.selected_weights,d.host_weights.data(),p.top_k*sizeof(*d.selected_weights),
                           cudaMemcpyHostToDevice,stream),"publish Ergo expert addresses");
    }

    void resolve_selected_weights(Dev& d,const Layer& t,const Weights& z,size_t l) {
        if (!z.indirect_decode) return;
        const auto* picks=d.resident_picks+(l-layout.devices[d.id].begin)*p.top_k;
        d.timeline.mark(TgPhase::h2d,d.stream);
        ck(cudaMemcpyAsync(d.selected.data(),picks,p.top_k*sizeof(int),cudaMemcpyDeviceToHost,d.stream),
           "read Ergo expert IDs for cache lookup");
        d.sync();
        upload_selected_weights(d,t,z,l,d.selected.data(),d.stream);
        d.timeline.mark(TgPhase::dense_ffn,d.stream);
    }

    void overlap_shared_load(Dev& d,const Layer& t,const Weights& z,size_t l) {
        const auto* picks=d.resident_picks+(l-layout.devices[d.id].begin)*p.top_k;
        ck(cudaMemcpyAsync(d.overlap_picks.get(),picks,p.top_k*sizeof(int),cudaMemcpyDeviceToHost,d.stream),
           "read Ergo expert IDs before shared FFN");
        ck(cudaEventRecord(d.routes_ready,d.stream),"record Ergo route readback");
        d.timeline.mark(TgPhase::dense_ffn,d.stream);
        shared_ffn(d,t,{z.up,z.down,z.sharedn},d.x,d.branch);
        // Only the wait still exposed after the shared FFN is on the critical path.
        d.timeline.mark(TgPhase::h2d,d.stream);
        ck(cudaEventSynchronize(d.routes_ready),"wait for Ergo route IDs");
        // This readback also follows all prior consumers of LRU slots and the pointer table.
        try {
            upload_selected_weights(d,t,z,l,d.overlap_picks.get(),d.weight_copy);
            ck(cudaEventRecord(d.weights_ready,d.weight_copy),"record Ergo weight uploads");
            ck(cudaStreamWaitEvent(d.stream,d.weights_ready,0),"join Ergo weight uploads");
        } catch (...) {
            (void)cudaStreamSynchronize(d.weight_copy);
            throw;
        }
        ++d.stat.tg_load_overlap_layers;
    }

    void quantize_selected_down(Dev& d,const Weights& z,float* hidden,int rows,
                                int8_t* q8,float* scale) {
        const int ff=p.expert_ff;
        if (z.rht_down) {
            relu_sq<<<(rows*ff+255)/256,256,0,d.stream>>>(hidden,rows*ff);
            // Each block owns disjoint 256-element input/output coordinates.
            ergo_rht256<<<dim3(ff/256,rows),256,0,d.stream>>>(hidden,hidden,z.rht_down,ff);
            quantize<<<rows*(ff/32),32,0,d.stream>>>(hidden,q8,scale);
        } else {
            quantize_relu_sq<<<rows*(ff/32),32,0,d.stream>>>(hidden,q8,scale);
        }
    }

    void selected_experts(Dev& d,const Layer& t,const Weights& z,size_t l) {
        const int n=p.embd, ff=p.expert_ff, top=p.top_k;
        const auto s=d.stream;
        const auto* picks=d.resident_picks+(l-layout.devices[d.id].begin)*top;
        const auto* table=z.indirect_decode ? d.selected_weights : nullptr;
        d.timeline.mark(TgPhase::experts,s);
        prepare_decode_up(d,z);
        const iq::MvJob up{z.resident,size_t(t.up_exps->row_bytes),t.up_exps->type(),n,ff,1,
                           d.decode_up_q8,d.decode_up_scale,d.resident_hidden,size_t(ff)};
        if (!iq::mv_selected(up,top,picks,table ? 0 : t.expert_bytes,0,0,ff,s,table))
            throw std::runtime_error("unsupported Ergo selected up projection");
        quantize_selected_down(d,z,d.resident_hidden,top,d.resident_q8,d.resident_scale);
        const size_t down_offset=t.up_exps->expert_bytes();
        const iq::MvJob down{table ? nullptr : z.resident+down_offset,size_t(t.down_exps->row_bytes),
                            t.down_exps->type(),ff,n,1,d.resident_q8,d.resident_scale,d.resident_down,size_t(n)};
        if (!iq::mv_selected(down,top,picks,table ? down_offset : t.expert_bytes,ff,ff/32,n,s,table))
            throw std::runtime_error("unsupported Ergo selected down projection");
        normalize_resident_experts<<<top,256,0,s>>>(d.resident_norm,d.resident_down,f32(z.expn),picks,n,p.epsilon);
        sum_experts<<<(n+255)/256,256,0,s>>>(d.sum,d.resident_norm,d.resident_gain,n,top);
    }

    void add_routed_ffn(Dev& d, const Weights& z) {
        const auto s=d.stream;
        const int n=p.embd;
        add<<<(n+255)/256,256,0,s>>>(d.sum,d.branch,n);
        rms<<<1,256,0,s>>>(d.state,d.sum,f32(z.fp),n,p.epsilon,d.state,f32(z.fr),1,false);
    }

    void remote_shared_ffn(Dev& owner, const Layer& t, const Weights& z, size_t l) {
        const size_t bytes=size_t(p.embd)*sizeof(float);
        ck(cudaEventRecord(owner.shared_ready,owner.stream),"publish Ergo shared FFN input");
        ck(cudaStreamWaitEvent(owner.shared_copy,owner.shared_ready,0),"wait for Ergo shared FFN input");
        ck(cudaMemcpyAsync(shared_input.get(),owner.x,bytes,cudaMemcpyDeviceToHost,owner.shared_copy),
           "read Ergo shared FFN input");
        mv(owner,*t.router,z.router,owner.x,owner.router);
        owner.timeline.mark(TgPhase::routing,owner.stream);
        select_decode_routes(owner,t,z,l);
        ck(cudaStreamSynchronize(owner.shared_copy),"finish Ergo shared FFN input copy");

        auto& helper=*shared_worker;
        helper.select();
        ck(cudaMemcpyAsync(helper.x,shared_input.get(),bytes,cudaMemcpyHostToDevice,helper.stream),
           "upload Ergo shared FFN input");
        shared_ffn(helper,t,z.remote_ffn,helper.x,helper.branch);
        ck(cudaMemcpyAsync(shared_output.get(),helper.branch,bytes,cudaMemcpyDeviceToHost,helper.stream),
           "read Ergo shared FFN output");
        owner.select();
        resolve_selected_weights(owner,t,z,l);
        selected_experts(owner,t,z,l);
        helper.select();
        helper.sync();
        owner.select();
        ck(cudaMemcpyAsync(owner.branch,shared_output.get(),bytes,cudaMemcpyHostToDevice,owner.stream),
           "join Ergo shared FFN output");
        // The next layer's input event follows the join and the residual. Its
        // host wait also protects this output buffer from reuse by the helper.
        add_routed_ffn(owner,z);
        ++owner.stat.tg_shared_ffn_layers;
    }

    template<class Launch>
    bool launch_resident_graph(Dev& d,size_t l,const Launch& launch) {
        if (!graphs_requested || d.timeline.sampling() || d.graph_capture_failed || d.resident_graphs.empty())
            return false;
        auto& exec=d.resident_graphs[l-layout.devices[d.id].begin];
        if (!exec) {
            if (cudaStreamBeginCapture(d.stream,cudaStreamCaptureModeThreadLocal)!=cudaSuccess) {
                (void)cudaGetLastError();
                d.graph_capture_failed=true;
                return false;
            }
            cudaGraph_t graph=nullptr;
            try { launch(); }
            catch (const std::runtime_error&) {
                (void)cudaStreamEndCapture(d.stream,&graph);
                if (graph) (void)cudaGraphDestroy(graph);
                (void)cudaGetLastError();
                d.graph_capture_failed=true;
                return false; // Retry eagerly so unsupported operations report their normal errors.
            }
            const auto ended=cudaStreamEndCapture(d.stream,&graph);
            const bool ok=ended==cudaSuccess && graph && cudaGraphInstantiate(&exec,graph,0)==cudaSuccess;
            if (graph) (void)cudaGraphDestroy(graph);
            if (!ok) {
                (void)cudaGetLastError();
                d.graph_capture_failed=true;
                return false;
            }
        }
        ck(cudaGraphLaunch(exec,d.stream),"launch Ergo resident FFN graph");
        ++d.stat.tg_graph_layers;
        return true;
    }

    void run_layer(Dev& d, size_t l, int pos, std::ostream* trace) {
        const int n = p.embd;
        const auto& t = p.layers[l];
        const auto& z = w[l];
        const auto s = d.stream;
        d.timeline.enter(l,s);
        if (can_route_on_gpu(z,trace)) {
            layer_attention<false>(d,l,pos,d.state,d.x,trace);
            ffn_input(d,t,z,d.attn,d.state,d.x,d.branch);
            if (z.remote_ffn.up) remote_shared_ffn(d,t,z,l);
            else {
                const auto select=[&] {
                    mv(d,*t.router,z.router,d.x,d.router);
                    d.timeline.mark(TgPhase::routing,s);
                    select_decode_routes(d,t,z,l);
                };
                // On a cache-backed layer the host must resolve weight addresses
                // before replay. The shared FFN is independent of that lookup.
                const bool overlap=z.indirect_decode && d.weight_copy;
                if (z.indirect_decode) {
                    select();
                    if (overlap) overlap_shared_load(d,t,z,l);
                    else resolve_selected_weights(d,t,z,l);
                }
                const auto launch=[&] {
                    if (!overlap) shared_ffn(d,t,{z.up,z.down,z.sharedn},d.x,d.branch);
                    if (!z.indirect_decode) select();
                    selected_experts(d,t,z,l);
                    add_routed_ffn(d,z);
                };
                if (!launch_resident_graph(d,l,launch)) launch();
            }
            if (!z.indirect_decode) d.stat.hit+=p.top_k;
            ++d.stat.decode_up_reused;
            ++d.stat.gpu_routed_layers;
        } else {
            layer_prefix<false>(d,l,pos,d.state,d.x,d.branch,d.router,trace);
            if (t.router) {
                d.timeline.mark(TgPhase::routing,s);
                ck(cudaMemsetAsync(d.sum,0,size_t(n)*sizeof(float),s),"clear routed expert sum");
                ck(cudaMemcpyAsync(d.logits_router.data(),d.router,size_t(t.experts)*sizeof(float),cudaMemcpyDeviceToHost,s),
                   "download Ergo routes");
                d.sync();
                route(d,t,z,l,trace,pos);
                add_routed_ffn(d,z);
            }
        }
        if (trace) trace_row(d,*trace,pos,l,"out",d.state,n);
    }

    float select_experts(Dev& d, const Layer& t, float* router, bool resident_rounding = false) {
        auto& selected = d.selected;
        auto& probabilities = d.probabilities;
        const auto* bias = reinterpret_cast<const float*>(t.bias->data());
        const auto end = selected.begin()+t.experts;
        std::iota(selected.begin(),end,0);
        for (int e = 0; e < t.experts; ++e) {
            probabilities[e] = resident_rounding ? resident_sigmoid(router[e]) : sigmoid(router[e]);
            router[e] = probabilities[e] + bias[e];
        }
        std::partial_sort(selected.begin(), selected.begin()+p.top_k, end, [&](int a,int b) {
            return router[a] > router[b] || (router[a] == router[b] && a < b);
        });
        float denom = 1;
        if (p.expert_normalize) {
            float sum = 0;
            for (int j = 0; j < p.top_k; ++j) sum += probabilities[selected[j]];
            denom = std::max(6.103515625e-5f, sum);
        }
        return denom;
    }

    const uint8_t* expert_weights(Dev& d, const Layer& t, const Weights& z, size_t l, int e, uint64_t rows,
                                  ExpertUse use,cudaStream_t selected_copy=nullptr) {
        const int slot = resident_slot[l][e];
        if (slot >= 0) {
            d.stat.hit += rows;
            return z.resident + size_t(slot)*t.expert_bytes;
        }
        const size_t up = t.up_exps->expert_bytes(), down = t.down_exps->expert_bytes();
        auto* dst = d.stage;
        const size_t key = (l-d.cache_first)*p.experts+e;
        size_t cached = ExpertCache::miss;
        if (use == ExpertUse::decode && d.cache) {
            cached = d.cache->find(key);
            if (cached != ExpertCache::miss) {
                d.stat.hit += rows;
                d.stat.cache_hits += rows;
                return d.cached_weights + cached*d.cache_stride;
            }
            cached = d.cache->reserve();
            dst = d.cached_weights + cached*d.cache_stride;
        } else if (use == ExpertUse::prefill && d.prefill_cache) {
            d.prefill_cache->observe(key);
            cached = d.prefill_cache->find(key);
            if (cached != PrefillExpertCache::miss) {
                d.stat.hit += rows;
                ++d.stat.pp_cache_hits;
                return d.prefill_weights + cached*d.cache_stride;
            }
            cached = d.prefill_cache->reserve(key);
            if (cached != PrefillExpertCache::miss) dst = d.prefill_weights + cached*d.cache_stride;
        }
        // The selected path fences previous readers at route readback and joins
        // uploads before replay. Other callers use stream order for both.
        const auto stream=selected_copy ? selected_copy : d.stream;
        if (!selected_copy) d.timeline.mark(TgPhase::h2d,d.stream);
        const auto host_start = Clock::now();
        ck(cudaMemcpyAsync(dst,t.up_exps->expert(e),up,cudaMemcpyHostToDevice,stream),"stage Ergo expert up");
        ck(cudaMemcpyAsync(dst+up,t.down_exps->expert(e),down,cudaMemcpyHostToDevice,stream),"stage Ergo expert down");
        d.stat.stage_host_ns += ns_since(host_start);
        if (!selected_copy) d.timeline.mark(TgPhase::experts,d.stream);
        if (cached != ExpertCache::miss) {
            if (use == ExpertUse::decode) d.cache->publish(cached,key);
            else d.prefill_cache->publish(cached,key);
        }
        d.stat.staged += rows;
        ++d.stat.uploads;
        d.stat.bytes += up + down;
        return dst;
    }

    void expert_mlp(Dev& d, const Layer& t, const Weights& z, const uint8_t* q, const float* x,
                    bool rotated_up = false, bool prepared_up = false) {
        if (prepared_up) {
            mv_quantized(d,*t.up_exps,q,d.decode_up_q8,d.decode_up_scale,d.hidden);
        } else {
            if (z.rht_up && !rotated_up) {
                ergo_rht256<<<p.embd/256,256,0,d.stream>>>(x,d.rotated,z.rht_up,p.embd);
                x = d.rotated;
            }
            mv(d,*t.up_exps,q,x,d.hidden);
        }
        relu_sq<<<(p.expert_ff+255)/256,256,0,d.stream>>>(d.hidden,p.expert_ff);
        const float* hidden = d.hidden;
        if (z.rht_down) {
            ergo_rht256<<<p.expert_ff/256,256,0,d.stream>>>(hidden,d.rotated,z.rht_down,p.expert_ff);
            hidden = d.rotated;
        }
        mv(d,*t.down_exps,q+t.up_exps->expert_bytes(),hidden,d.tmp);
    }

    void expert_mlp_group(Dev& d, const Layer& t, const Weights& z, const uint8_t* q, const float* norm,
                          const float* inputs, const int* order, int count) {
        static_assert(iq2_s_type==iq::kIQ2_S && iq2_xxs_type==iq::kIQ2_XXS);
        const int nx = p.embd, nh = p.expert_ff;
        const auto s = d.stream;
        quantize_expert_tile<<<dim3(nx/32,count),32,0,s>>>(inputs,d.group_q8,d.group_scale,nx,order,p.top_k);
        const iq::MvJob up{q,size_t(t.up_exps->row_bytes),t.up_exps->type(),nx,nh,count,
                           d.group_q8,d.group_scale,d.group_hidden,size_t(nh)};
        if (!iq::mv(&up,1,s)) throw std::runtime_error("unsupported grouped Ergo up projection");
        relu_sq<<<(count*nh+255)/256,256,0,s>>>(d.group_hidden,count*nh);
        const float* hidden = d.group_hidden;
        if (z.rht_down) {
            ergo_rht256<<<dim3(nh/256,count),256,0,s>>>(hidden,d.rht_group_down,z.rht_down,nh);
            hidden = d.rht_group_down;
        }
        quantize_expert_tile<<<dim3(nh/32,count),32,0,s>>>(hidden,d.group_q8,d.group_scale,nh,nullptr,1);
        const iq::MvJob down{q+t.up_exps->expert_bytes(),size_t(t.down_exps->row_bytes),t.down_exps->type(),nh,nx,count,
                             d.group_q8,d.group_scale,d.group_down,size_t(nx)};
        if (!iq::mv(&down,1,s)) throw std::runtime_error("unsupported grouped Ergo down projection");
        // Apply the original row RMS and scatter into the original top-k slots.
        rms_expert_tile<<<count,256,0,s>>>(d.batch_results,d.group_down,norm,order,nx,p.epsilon);
        ++d.stat.pp_group_calls;
        d.stat.pp_group_rows += count;
    }

    void prepare_decode_up(Dev& d,const Weights& z) {
        const int n=p.embd;
        const float* input=d.x;
        if (z.rht_up) {
            ergo_rht256<<<n/256,256,0,d.stream>>>(input,d.rotated,z.rht_up,n);
            input=d.rotated;
        }
        quantize<<<n/32,32,0,d.stream>>>(input,d.decode_up_q8,d.decode_up_scale);
    }

    void route(Dev& d, const Layer& t, const Weights& z, size_t l, std::ostream* trace, int pos) {
        const auto& selected = d.selected;
        const auto& probabilities = d.probabilities;
        const float denom = select_experts(d,t,d.logits_router.data(),decode && z.route_bias);
        const int n = p.embd;
        if (learning) profile->observe(l,std::span(selected).first(p.top_k),decode);
        if (capture_token)
            std::copy_n(selected.begin(),p.top_k,split_trace.routes.begin()+
                        (split_trace.steps*w.size()+l)*size_t(p.top_k));
        d.timeline.mark(TgPhase::experts,d.stream);
        const int type = t.up_exps->type();
        const bool prepared_up = decode && decode_up_reuse && d.decode_up_q8 &&
                                 (type==iq2_s_type || type==iq2_xxs_type);
        if (prepared_up) {
            // All top-k up projections share this input and the tensor's up mask.
            // Keep it separate from the per-expert down projection's scratch.
            prepare_decode_up(d,z);
            ++d.stat.decode_up_reused;
        }
        if (trace) *trace << "route " << pos << ' ' << l;
        for (int j = 0; j < p.top_k; ++j) {
            const int e = selected[j];
            const auto* q = expert_weights(d,t,z,l,e,1,decode ? ExpertUse::decode : ExpertUse::transient);
            const float weight = probabilities[e] / denom * p.expert_scale;
            if (trace) *trace << ' ' << e << ':' << weight;
            expert_mlp(d,t,z,q,d.x,false,prepared_up);
            // The normalization weight belongs to the selected expert, not to the slot in top-k.
            rms<<<1,256,0,d.stream>>>(d.sum,d.tmp,f32(z.expn)+size_t(e)*n,n,p.epsilon,nullptr,nullptr,weight,true);
        }
        if (trace) *trace << '\n';
    }

    void batch_attention(Dev& d,const Layer& t,const Weights& z,int pos,int count) {
        if (t.swa) {
            ++d.stat.pp_swa_batches;
            for (int j=0;j<count;j+=prefill_swa_queries) {
                const int rows=std::min(prefill_swa_queries,count-j);
                const dim3 grid((z.window+7)/8,p.heads,rows);
                const size_t off=size_t(j)*p.heads*p.head_dim;
                const int ratio=p.heads/p.kv_heads;
                scores<true,false,true><<<grid,256,0,d.stream>>>(d.prefill_scores,d.prefill_q+off,z.keys,
                    p.head_dim,p.kv_heads,ratio,z.ring,pos+j,z.window,z.batch_keys,pos);
                swa_prompt_softmax<<<dim3(p.heads,rows),256,0,d.stream>>>(d.prefill_scores,pos+j,p.heads,z.window);
                mix_values<true,true><<<dim3(1,p.heads,rows),128,0,d.stream>>>(d.prefill_out+off,d.prefill_scores,z.vals,
                    p.head_dim,p.kv_heads,ratio,z.ring,pos+j,z.window,z.batch_vals,pos);
            }
        } else if (prefill_attention==PrefillAttention::tiled && d.flash_capable && pos+count>=1024) {
            ++d.stat.pp_tiled_batches;
            // Restrict partials to 16 queries so they fit the existing score buffer.
            for (int j=0;j<count;j+=16) {
                const size_t off=size_t(j)*p.heads*p.head_dim;
                prefill::flash_attention(d.prefill_q+off,z.keys,z.vals,z.batch_keys,z.batch_vals,pos,pos+j,
                    std::min(16,count-j),p.heads,p.kv_heads,d.prefill_scores,d.prefill_out+off,d.stream);
            }
        } else {
            prefill_attention_grouped(d.prefill_q,z.keys,z.vals,z.batch_keys,z.batch_vals,pos,count,
                                      p.heads,p.kv_heads,p.head_dim,d.prefill_scores,d.prefill_out,d.stream);
        }
    }

    // Reuse each weight tile for multiple tokens, with the original dot-products.
    template <auto project>
    void batch_projection_prefix(Dev& d, size_t l, int pos, int count, bool batched, std::ostream* trace) {
        const auto& t = p.layers[l];
        const auto& z = w[l];
        const auto s = d.stream;
        const int n = p.embd, qw = p.heads*p.head_dim, kv = p.kv_heads*p.head_dim, stride = qw+2*kv;
        const int ff = int(t.up->info->shape[1]);
        for (int j=0; j<count; ++j) {
            const size_t off=size_t(j)*n;
            rms<<<1,256,0,s>>>(d.batch_x+off,d.batch_state+off,f32(z.an),n,p.epsilon,nullptr,nullptr,1,false);
        }
        if (t.qkv) project(d,*t.qkv,z.qkv,d.batch_x,d.projection_qkv,count,n,stride);
        else {
            project(d,*t.q,z.q,d.batch_x,d.projection_qkv,count,n,stride);
            project(d,*t.k,z.k,d.batch_x,d.projection_qkv+qw,count,n,stride);
            project(d,*t.v,z.v,d.batch_x,d.projection_qkv+qw+kv,count,n,stride);
        }
        for (int j=0; j<count; ++j) {
            auto* q=d.projection_qkv+size_t(j)*stride;
            auto* nq=batched ? d.prefill_q+size_t(j)*qw : q;
            finish_qkv<true>(d,l,pos+j,q,q+qw,q+qw+kv,nq,trace,pos);
            if (!batched) layer_mix<true>(d,l,pos+j,nq,d.projection_attn+size_t(j)*qw,pos);
        }
        if (batched)
            batch_attention(d,t,z,pos,count);
        project(d,*t.attn_out,z.ao,batched ? d.prefill_out : d.projection_attn,d.batch_branch,count,qw,n);
        for (int j=0; j<count; ++j) {
            const size_t off=size_t(j)*n;
            auto* state=d.batch_state+off;
            rms<<<1,256,0,s>>>(state,d.batch_branch+off,f32(z.ap),n,p.epsilon,state,f32(z.ar),1,false);
            rms<<<1,256,0,s>>>(d.batch_x+off,state,f32(z.fn),n,p.epsilon,nullptr,nullptr,1,false);
        }
        project(d,*t.up,z.up,d.batch_x,d.projection_ffn,count,n,ff);
        relu_sq<<<(count*ff+255)/256,256,0,s>>>(d.projection_ffn,count*ff);
        project(d,*t.down,z.down,d.projection_ffn,d.batch_branch,count,ff,n);
        for (int j=0; j<count; ++j) {
            const size_t off=size_t(j)*n;
            auto* branch=d.batch_branch+off;
            auto* state=d.batch_state+off;
            if (t.router) {
                rms<<<1,256,0,s>>>(branch,branch,f32(z.sharedn),n,p.epsilon,nullptr,nullptr,1,false);
                mv(d,*t.router,z.router,d.batch_x+off,d.batch_router+size_t(j)*t.experts);
            } else {
                rms<<<1,256,0,s>>>(state,branch,f32(z.fp),n,p.epsilon,state,f32(z.fr),1,false);
            }
        }
    }

    void host_prompt_moe(Dev& d,const Layer& t,const Weights& z,size_t l,int pos,int count,std::ostream* trace) {
        const size_t n=p.embd;
        const auto s=d.stream;
        auto& router_rows = d.router_rows;
        auto& experts = d.experts;
        auto& gains = d.gains;
        auto& order = d.order;
        const auto& selected = d.selected;
        const auto& probabilities = d.probabilities;
        ck(cudaMemcpyAsync(router_rows.data(),d.batch_router,size_t(count)*t.experts*sizeof(float),
                           cudaMemcpyDeviceToHost,s),"download Ergo batch routes");
        d.sync();
        const int top = p.top_k, pairs = count*top;
        for (int j = 0; j < count; ++j) {
            const float denom = select_experts(d,t,router_rows.data()+size_t(j)*t.experts);
            if (trace) *trace << "route " << pos+j << ' ' << l;
            for (int k = 0; k < top; ++k) {
                const int e = selected[k], at = j*top+k;
                experts[at] = e;
                gains[at] = probabilities[e] / denom * p.expert_scale;
                if (trace) *trace << ' ' << e << ':' << gains[at];
            }
            if (trace) *trace << '\n';
        }
        if (learning) std::copy_n(experts.begin(),pairs,route_history()+l*experts.size());
        ck(cudaMemcpyAsync(d.batch_gains,gains.data(),size_t(pairs)*sizeof(float),cudaMemcpyHostToDevice,s),
           "upload Ergo batch route weights");
        std::iota(order.begin(),order.begin()+pairs,0);
        std::sort(order.begin(),order.begin()+pairs,[&](int a, int b) { return experts[a]<experts[b]; });
        const bool grouped = !decode && prefill_experts==PrefillExperts::grouped &&
                             d.group_rows>1 && grouped_experts_supported(t);
        if (grouped)
            ck(cudaMemcpyAsync(d.batch_order,order.data(),size_t(pairs)*sizeof(int),cudaMemcpyHostToDevice,s),
               "upload Ergo grouped expert order");
        // All experts in the tensor share the layer's up mask. Rotate each
        // input once before dispatching it to the selected experts.
        const bool rotated_up = grouped && z.rht_up;
        const float* inputs = d.batch_x;
        if (rotated_up) {
            ergo_rht256<<<dim3(p.embd/256,count),256,0,s>>>(inputs,d.rht_batch_up,z.rht_up,p.embd);
            inputs = d.rht_batch_up;
        }
        for (int from = 0; from < pairs;) {
            const int e = experts[order[from]];
            int to = from+1;
            while (to < pairs && experts[order[to]] == e) ++to;
            const auto* q = expert_weights(d,t,z,l,e,to-from,decode ? ExpertUse::transient : ExpertUse::prefill);
            const auto* norm = f32(z.expn)+size_t(e)*n;
            while (grouped && to-from>1) {
                const int take = std::min(d.group_rows,to-from);
                expert_mlp_group(d,t,z,q,norm,inputs,d.batch_order+from,take);
                from += take;
            }
            for (; from < to; ++from) {
                const int at = order[from];
                expert_mlp(d,t,z,q,inputs+size_t(at/top)*n,rotated_up);
                // Store the per-expert normalized output in top-k order. Multiplication and
                // accumulation happen together, with the same FMA and order as token decode.
                rms<<<1,256,0,s>>>(d.batch_results+size_t(at)*n,d.tmp,norm,
                                   p.embd,p.epsilon,nullptr,nullptr,1,false);
            }
        }
        sum_experts<<<dim3((n+255)/256,count),256,0,s>>>(d.batch_x,d.batch_results,d.batch_gains,p.embd,top);
    }

    // Diagnostic mode checks both routers on exactly the same logits.
    void check_prompt_router(Dev& d,const Layer& t,int count) {
        const int pairs=count*p.top_k;
        ck(cudaMemcpyAsync(d.router_rows.data(),d.batch_router,size_t(count)*t.experts*sizeof(float),
                           cudaMemcpyDeviceToHost,d.stream),"check Ergo router scores");
        ck(cudaMemcpyAsync(d.experts.data(),d.prompt_picks,pairs*sizeof(int),
                           cudaMemcpyDeviceToHost,d.stream),"check Ergo router IDs");
        ck(cudaMemcpyAsync(d.gains.data(),d.batch_gains,pairs*sizeof(float),
                           cudaMemcpyDeviceToHost,d.stream),"check Ergo router gains");
        d.sync();
        for (int j=0;j<count;++j) {
            const float denom=select_experts(d,t,d.router_rows.data()+size_t(j)*t.experts);
            for (int k=0;k<p.top_k;++k) {
                const int ref=d.selected[k], at=j*p.top_k+k;
                if (d.experts[at]!=ref) ++d.stat.pp_route_id_diffs;
                if (d.gains[at]!=d.probabilities[ref]/denom*p.expert_scale) ++d.stat.pp_route_gain_diffs;
            }
        }
        d.stat.pp_route_checked+=pairs;
    }

    void resident_prompt_moe(Dev& d,const Layer& t,const Weights& z,size_t layer,int count) {
        const int n=p.embd, ff=p.expert_ff, pairs=count*p.top_k, capacity=(pairs+7)/8+t.experts;
        const auto stream=d.stream;
        ck(cudaMemsetAsync(d.expert_cursor,0,t.experts*sizeof(int),stream),"clear Ergo expert counts");
        select_resident_experts<true><<<count,resident_route_experts,0,stream>>>(d.batch_router,f32(z.prompt_bias),
            t.experts,p.expert_normalize,p.expert_scale,d.prompt_picks,d.batch_gains,d.expert_cursor);
        if (check_prompt_routes) check_prompt_router(d,t,count);
        make_expert_tiles<<<1,resident_route_experts,0,stream>>>(d.expert_cursor,t.experts,d.expert_tiles,d.tile_count);
        bucket_prompt_rows<<<(pairs+255)/256,256,0,stream>>>(d.prompt_picks,pairs,d.expert_cursor,d.batch_order,d.prompt_inverse);
        if (learning)
            ck(cudaMemcpyAsync(route_history()+layer*d.experts.size(),d.prompt_picks,pairs*sizeof(int),
                               cudaMemcpyDeviceToHost,stream),"record Ergo prompt routes");
        const float* inputs=d.batch_x;
        if (z.rht_up) {
            ergo_rht256<<<dim3(n/256,count),256,0,stream>>>(inputs,d.rht_batch_up,z.rht_up,n);
            inputs=d.rht_batch_up;
        }
        quantize_expert_tile<<<dim3(n/32,pairs),32,0,stream>>>(inputs,d.prompt_q8,d.prompt_scales,n,d.batch_order,p.top_k);
        const iq::MvJob up{z.resident,size_t(t.up_exps->row_bytes),t.up_exps->type(),n,ff,1,
                           d.prompt_q8,d.prompt_scales,d.prompt_hidden,size_t(ff)};
        if (!iq::mv_expert_tiles(up,t.expert_bytes,d.expert_tiles,d.tile_count,capacity,stream))
            throw std::runtime_error("unsupported Ergo prompt up projection");
        quantize_selected_down(d,z,d.prompt_hidden,pairs,d.prompt_q8,d.prompt_scales);
        const iq::MvJob down{z.resident+t.up_exps->expert_bytes(),size_t(t.down_exps->row_bytes),
                            t.down_exps->type(),ff,n,1,d.prompt_q8,d.prompt_scales,d.batch_results,size_t(n)};
        if (!iq::mv_expert_tiles(down,t.expert_bytes,d.expert_tiles,d.tile_count,capacity,stream))
            throw std::runtime_error("unsupported Ergo prompt down projection");
        normalize_sorted_experts<<<pairs,256,0,stream>>>(d.batch_results,d.prompt_picks,d.batch_order,f32(z.expn),n,p.epsilon);
        sum_sorted_experts<<<dim3((n+255)/256,count),256,0,stream>>>(d.batch_x,d.batch_results,d.prompt_inverse,d.batch_gains,n,p.top_k);
        d.stat.hit+=pairs;
        ++d.stat.pp_device_routes;
    }

    void run_batch_layer(Dev& d, size_t l, int pos, int count, std::ostream* trace,
                         std::span<float> taps) {
        const auto& t = p.layers[l];
        const auto& z = w[l];
        const auto s = d.stream;
        const size_t n = p.embd;
        // DSpark taps are layer inputs, regardless of which projection path
        // executes the rows. Capture them before either path mutates the state.
        if (!taps.empty() && capture_at[l] >= 0) {
            const int first = count-int(taps.size()/tap_width);
            for (int j=first; j<count; ++j) {
                const size_t tap = size_t(j-first)*tap_width+size_t(capture_at[l])*n;
                ck(cudaMemcpyAsync(taps.data()+tap,d.batch_state+size_t(j)*n,n*sizeof(float),
                                   cudaMemcpyDeviceToHost,s),"capture batch Ergo DSpark layer input");
            }
        }
        const bool batched = !decode && prefill_attention!=PrefillAttention::reference &&
                             (!t.swa || prefill_attention!=PrefillAttention::global_batched);
        if (!decode && count>1 && prefill_mxfp8==PrefillMxfp8::grouped && grouped_mxfp8_supported(t)) {
            batch_projection_prefix<mv_mxfp8_batch>(d,l,pos,count,batched,trace);
            ++d.stat.pp_mxfp8_batches;
        } else if (!decode && count>1 && prefill_experts==PrefillExperts::grouped &&
                   d.projection_q8 && grouped_quant_projections_supported(t)) {
            batch_projection_prefix<mv_quant_batch>(d,l,pos,count,batched,trace);
            ++d.stat.pp_quant_batches;
        } else {
            const size_t qwidth = size_t(p.heads)*p.head_dim;
            for (int j = 0; j < count; ++j) {
                const size_t off = size_t(j)*n;
                auto* state = d.batch_state+off;
                if (batched) layer_qkv<true>(d,l,pos+j,state,d.batch_x+off,trace,pos,d.prefill_q+size_t(j)*qwidth);
                else layer_prefix<true>(d,l,pos+j,state,d.batch_x+off,d.batch_branch+off,
                                        t.router ? d.batch_router+size_t(j)*t.experts : nullptr,trace,pos);
            }
            if (batched) {
                batch_attention(d,t,z,pos,count);
                for (int j = 0; j < count; ++j) {
                    const size_t off=size_t(j)*n;
                    layer_tail(d,l,d.prefill_out+size_t(j)*qwidth,d.batch_state+off,d.batch_x+off,d.batch_branch+off,
                               t.router ? d.batch_router+size_t(j)*t.experts : nullptr);
                }
            }
        }
        if (t.router) {
            if (!decode && !trace && z.prompt_bias && prefill_experts==PrefillExperts::grouped)
                resident_prompt_moe(d,t,z,l,count);
            else host_prompt_moe(d,t,z,l,pos,count,trace);
            for (int j = 0; j < count; ++j) {
                const size_t off = size_t(j)*n;
                auto* state = d.batch_state+off;
                auto* sum = d.batch_x+off;
                add<<<(n+255)/256,256,0,s>>>(sum,d.batch_branch+off,p.embd);
                rms<<<1,256,0,s>>>(state,sum,f32(z.fp),p.embd,p.epsilon,state,f32(z.fr),1,false);
            }
        }
        if (trace) for (int j = 0; j < count; ++j)
            trace_row(d,*trace,pos+j,l,"out",d.batch_state+size_t(j)*n,p.embd);
    }

    static void trace_row(Dev& d, std::ostream& out, int pos, size_t layer, const char* name, const float* ptr, int n) {
        std::vector<float> row(static_cast<size_t>(n));
        ck(cudaMemcpyAsync(row.data(),ptr,row.size()*sizeof(float),cudaMemcpyDeviceToHost,d.stream),"trace Ergo row");
        d.sync();
        out << name << ' ' << pos << ' ' << layer;
        for (float a : row) out << ' ' << a;
        out << '\n';
    }

    void memory_report(std::ostream& out_stream) const {
        for (size_t i = 0; i < dev.size(); ++i) {
            const auto& d = *dev[i];
            const auto& l = layout.devices[i];
            d.select();
            size_t free = 0, total = 0;
            ck(cudaMemGetInfo(&free,&total),"query Ergo device memory");
            char pci[32] = {};
            ck(cudaDeviceGetPCIBusId(pci,sizeof pci,d.id),"query Ergo PCI identity");
            const auto hot = std::accumulate(layout.residents.begin()+std::ptrdiff_t(l.begin),
                                             layout.residents.begin()+std::ptrdiff_t(l.end),0);
            const bool helper=shared_worker && shared_worker->id==d.id;
            const size_t shared_weights=helper ? shared_ffn_weight_bytes : 0;
            const size_t shared_scratch=helper ? shared_worker->allocated-shared_weights : 0;
            out_stream << "VRAM dev=" << d.id << " pci=" << pci << " total=" << total << " free=" << free
                       << " weights=" << l.fixed+shared_weights << " pool=" << l.resident+l.expert_cache << " kv=" << l.kv
                       << " drafter=" << (draft && i+1 == dev.size() ? draft->bytes : 0)
                       << " batch=" << l.batch << " prompt=" << l.batch
                       << " expert_cache=" << l.expert_cache << " cache_slots=" << l.cache_slots
                       << " prefill_slots=" << d.prefill_slots << " decode_slots=" << l.cache_slots-d.prefill_slots
                       << " act=" << d.allocated+shared_scratch-l.fixed-l.resident-l.expert_cache-l.kv
                                       -(draft && i+1 == dev.size() ? draft->bytes : 0)
                       << " slots=" << hot << " layers=" << l.begin << '-' << l.end-1 << '\n';
        }
    }

    // Only committed final-layer states enter this ring. A strict truncation
    // can then re-project the original state without replaying even the last token.
    void save_tail(Dev& d, int pos, int count, const float* states) {
        const int rows = tail_state_rows(ctx);
        for (int j = std::max(0,count-rows); j < count;) {
            const int slot = (pos+j)%rows, take = std::min(rows-slot,count-j);
            ck(cudaMemcpyAsync(tail_states+size_t(slot)*p.embd,states+size_t(j)*p.embd,
                               size_t(take)*p.embd*sizeof(float),cudaMemcpyDeviceToDevice,d.stream),
               "retain Ergo tail states");
            j += take;
        }
    }

    void project_output(Dev& d, const float* state) {
        rms<<<1,256,0,d.stream>>>(d.x,state,f32(out_norm),p.embd,p.epsilon,nullptr,nullptr,1,false);
        mv(d,*p.output,out,d.x,d.logits);
    }

    void restore_logits(int pos, std::span<float> logits) {
        if (batch_size || pos<0 || pos>=ctx || logits.size()!=size_t(p.vocab))
            throw std::runtime_error("invalid Ergo tail position or logits size");
        auto& d = *dev.back();
        d.select();
        project_output(d,tail_states+size_t(pos%tail_state_rows(ctx))*p.embd);
        ck(cudaMemcpyAsync(logits.data(),d.logits,logits.size_bytes(),cudaMemcpyDeviceToHost,d.stream),
           "restore Ergo tail logits");
        d.sync();
    }

    void step(int token, int pos, std::span<float> logits, std::ostream* trace) {
        if (batch_size || token < 0 || token >= p.vocab || pos < 0 || pos >= ctx ||
            (!logits.empty() && logits.size() != size_t(p.vocab)))
            throw std::runtime_error("token, position or logits size outside Ergo model bounds");
        const bool sample = decode && tg_profile_every && tg_steps++%tg_profile_every==0;
        capture_token=decode && !split_trace.layers.empty() && split_trace.steps<split_limit;
        const bool capture_timing=capture_token && sample;
        for (size_t i = 0; i < dev.size(); ++i) {
            auto& d = *dev[i];
            const auto card_start = decode ? Clock::now() : Clock::time_point{};
            d.select();
            d.timeline.begin(sample,d.stream);
            const auto bytes = size_t(p.embd)*sizeof(float);
            if (!i) embed(d,token,d.state);
            else if (peer[i]) {
                ck(cudaMemcpyPeerAsync(d.state,d.id,dev[i-1]->state,dev[i-1]->id,bytes,d.stream),"transfer peer activations");
            } else {
                ck(cudaMemcpyAsync(d.state,transfer,bytes,cudaMemcpyHostToDevice,d.stream),"upload peer activations");
            }
            for (size_t l = layout.devices[i].begin; l < layout.devices[i].end; ++l) {
                // DSpark names hidden-state indices (inputs to layers), not zero-based layer outputs.
                if (draft && capture_at[l] >= 0)
                    ck(cudaMemcpyAsync(tap_rows.data()+size_t(capture_at[l])*p.embd,d.state,bytes,
                                       cudaMemcpyDeviceToHost,d.stream),"capture Ergo DSpark layer input");
                const auto before=d.stat.bytes;
                run_layer(d,l,pos,trace);
                if (capture_timing) {
                    auto& m=split_trace.layers[l];
                    m.gpu=i;
                    ++m.samples;
                    m.h2d_bytes+=d.stat.bytes-before;
                }
            }
            if (i+1 < dev.size() && !peer[i+1]) {
                d.timeline.leave(TgPhase::edge,d.stream);
                ck(cudaMemcpyAsync(transfer,d.state,bytes,cudaMemcpyDeviceToHost,d.stream),"download peer activations");
            }
            if (i+1 == dev.size()) save_tail(d,pos,1,d.state);
            if (i+1 == dev.size() && !logits.empty()) {
                d.timeline.leave(TgPhase::lm_head,d.stream);
                project_output(d,d.state);
                d.timeline.mark(TgPhase::edge,d.stream);
                ck(cudaMemcpyAsync(logits.data(),d.logits,logits.size_bytes(),cudaMemcpyDeviceToHost,d.stream),"download Ergo logits");
            }
            const bool read_routes=decode && !trace && decode_up_reuse && d.resident_picks &&
                                   (learning || capture_token);
            if (read_routes)
                ck(cudaMemcpyAsync(d.resident_readback.data(),d.resident_picks,
                                   d.resident_readback.size()*sizeof(int),cudaMemcpyDeviceToHost,d.stream),
                   "read resident Ergo routes");
            ck(cudaPeekAtLastError(),"launch Ergo kernels");
            d.timeline.mark(TgPhase::count,d.stream);
            d.sync();
            if (read_routes) {
                const size_t first=layout.devices[i].begin;
                for (size_t l=first; l<layout.devices[i].end; ++l) {
                    if (!w[l].route_bias) continue;
                    const auto ids=std::span(d.resident_readback).subspan((l-first)*p.top_k,p.top_k);
                    if (learning) profile->observe(l,ids,true);
                    if (capture_token)
                        std::ranges::copy(ids,split_trace.routes.begin()+(split_trace.steps*w.size()+l)*size_t(p.top_k));
                }
            }
            if (decode) d.stat.decode_device_ns += ns_since(card_start);
            d.timeline.read(d.stat,capture_timing ? &split_trace : nullptr,i);
        }
        if (capture_token) ++split_trace.steps;
        capture_token=false;
        if (draft) {
            draft->inject(tap_rows.data(),pos);
            ck(cudaPeekAtLastError(),"launch Ergo DSpark context projection");
            dev.back()->sync();
        }
    }

    void batch_embed(Dev& d, std::span<const int> tokens) {
        for (size_t j = 0; j < tokens.size(); ++j)
            embed(d,tokens[j],d.batch_state+j*p.embd);
    }

    void batch_peer(Dev& d, const Dev& src, size_t bytes) {
        ck(cudaMemcpyPeerAsync(d.batch_state,d.id,src.batch_state,src.id,bytes,d.stream),
           "transfer Ergo batch peer activations");
    }

    void batch_layers(Dev& d, size_t i, int pos, int count, std::ostream* trace, std::span<float> taps) {
        if (!decode && d.prefill_cache) d.prefill_cache->begin_batch();
        for (size_t l = layout.devices[i].begin; l < layout.devices[i].end; ++l)
            run_batch_layer(d,l,pos,count,trace,taps);
    }

    void batch_logits(Dev& d, int count, std::span<float> logits, bool all) {
        if (logits.empty()) return;
        const int first = all ? 0 : count-1;
        for (int j = first; j < count; ++j) {
            const auto* state = d.batch_state+size_t(j)*p.embd;
            project_output(d,state);
            ck(cudaMemcpyAsync(logits.data()+size_t(j-first)*p.vocab,d.logits,
                               size_t(p.vocab)*sizeof(float),cudaMemcpyDeviceToHost,d.stream),"download batch Ergo logits");
        }
    }

    void finish_batch_layers(Dev& d) {
        ck(cudaPeekAtLastError(),"launch Ergo batch kernels");
        d.sync();
        if (!decode && d.prefill_cache) d.prefill_cache->end_batch();
    }

    void eval_batch(std::span<const int> tokens, int pos, std::span<float> logits,
                    bool all_logits, std::ostream* trace) {
        const int count = int(tokens.size());
        if (batch_size || batch < 2 || count < 1 || count > batch || pos < 0 || count > ctx-pos ||
            (!logits.empty() && logits.size() != size_t(p.vocab)*(all_logits ? count : 1)) ||
            std::ranges::any_of(tokens,[&](int tok) { return tok < 0 || tok >= p.vocab; }))
            throw std::runtime_error("invalid Ergo provisional batch");
        const size_t bytes = size_t(p.embd)*count*sizeof(float);
        for (size_t i = 0; i < dev.size(); ++i) {
            auto& d = *dev[i];
            d.select();
            if (!i) batch_embed(d,tokens);
            else if (peer[i]) batch_peer(d,*dev[i-1],bytes);
            else ck(cudaMemcpyAsync(d.batch_state,transfer,bytes,cudaMemcpyHostToDevice,d.stream),
                    "upload Ergo batch activations");
            batch_layers(d,i,pos,count,trace,std::span(tap_rows).first(size_t(count)*tap_width));
            if (i+1 == dev.size()) batch_logits(d,count,logits,all_logits);
            else if (!peer[i+1])
                ck(cudaMemcpyAsync(transfer,d.batch_state,bytes,cudaMemcpyDeviceToHost,d.stream),"download Ergo batch activations");
            finish_batch_layers(d);
        }
        batch_pos = pos;
        batch_size = count;
    }

    void commit_device(Dev& d, size_t i, int pos, int prefix, std::span<const float> taps) {
        const size_t kv = size_t(p.kv_heads)*p.head_dim;
        for (size_t l = layout.devices[i].begin; l < layout.devices[i].end; ++l) {
            const auto& z = w[l];
            // In a small SWA window an entire prefix may wrap. Keep only the
            // newest cap rows, copying at most two non-overlapping spans.
            for (int j = std::max(0,prefix-z.ring); j < prefix;) {
                const int slot = (pos+j)%z.ring, take = std::min(z.ring-slot,prefix-j);
                const size_t n = size_t(take)*kv*sizeof(__half), src = size_t(j)*kv, dst = size_t(slot)*kv;
                ck(cudaMemcpyAsync(z.keys+dst,z.batch_keys+src,n,cudaMemcpyDeviceToDevice,d.stream),"commit Ergo K");
                ck(cudaMemcpyAsync(z.vals+dst,z.batch_vals+src,n,cudaMemcpyDeviceToDevice,d.stream),"commit Ergo V");
                j += take;
            }
            if (learning && p.layers[l].router)
                profile->observe(l,std::span(route_history()+l*d.experts.size(),size_t(prefix)*p.top_k),decode);
        }
        if (i+1 == dev.size()) save_tail(d,pos,prefix,d.batch_state);
        if (i+1 == dev.size() && !taps.empty()) {
            const int rows = int(taps.size()/tap_width);
            for (int j = std::max(0,rows-draft->ring); j < rows; ++j)
                draft->inject(taps.data()+size_t(j)*tap_width,pos+prefix-rows+j);
        }
    }

    void commit_batch(int prefix) {
        if (!batch_size || prefix < 0 || prefix > batch_size)
            throw std::runtime_error("invalid Ergo batch commit");
        batch_size = 0;
        if (!prefix) return;
        for (size_t i = 0; i < dev.size(); ++i) {
            auto& d = *dev[i];
            d.select();
            commit_device(d,i,batch_pos,prefix,std::span(tap_rows).first(size_t(prefix)*tap_width));
            d.sync();
        }
    }

    void prefill_wave(std::span<const int> tokens, int pos, std::span<float> logits) {
        const int chunks=int(tokens.size()/batch);
        if (!pipeline || decode || batch_size || chunks<2 || chunks>8 || tokens.size()!=size_t(chunks*batch) ||
            pos<0 || chunks*batch>ctx-pos ||
            (!logits.empty() && logits.size()!=size_t(p.vocab)) ||
            std::ranges::any_of(tokens,[&](int tok) { return tok<0 || tok>=p.vocab; }))
            throw std::runtime_error("invalid Ergo prefill wave");
        const size_t bytes = size_t(p.embd)*batch*sizeof(float);
        // Each worker captures its layers of a chunk into disjoint buffer slots.
        // Drafting resumes after the whole wave, so only retain its final ring rows.
        const int skipped = draft ? std::max(0,int(tokens.size())-draft->ring) : 0;
        const size_t tapelements = (tokens.size()-skipped)*tap_width;
        if (tapelements>tap_rows.size()) tap_rows.resize(tapelements);
        const auto wave_taps = std::span(tap_rows).first(tapelements);
        PipelineLinks links(dev.size()-1);
        std::vector<std::future<void>> workers;
        workers.reserve(dev.size());
        std::exception_ptr failure;
        try {
            for (size_t i = 0; i < dev.size(); ++i) {
                workers.push_back(std::async(std::launch::async,[&,i] {
                    auto& d = *dev[i];
                    try {
                        d.select();
                        const bool last = i+1 == dev.size();
                        for (int chunk = 0; chunk < chunks; ++chunk) {
                            // A peer transfer reads batch_state itself. A staged
                            // transfer reads a separate pinned buffer per link.
                            if (chunk && !last && peer[i+1] && !links.wait(i,chunk-1,false)) return;
                            if (!i) batch_embed(d,tokens.subspan(size_t(chunk)*batch,batch));
                            else {
                                if (!links.wait(i-1,chunk,true)) return;
                                const auto& src = *dev[i-1];
                                if (peer[i]) batch_peer(d,src,bytes);
                                else ck(cudaMemcpyAsync(d.batch_state,src.outbound.get(),bytes,cudaMemcpyHostToDevice,d.stream),
                                        "upload Ergo pipeline activations");
                                d.sync();
                                links.mark(i-1,chunk,false);
                            }
                            const int at = pos+chunk*batch;
                            const int first = std::max(0,chunk*batch-skipped);
                            const int end = std::max(0,(chunk+1)*batch-skipped);
                            const auto taps = wave_taps.subspan(size_t(first)*tap_width,size_t(end-first)*tap_width);
                            batch_layers(d,i,at,batch,nullptr,taps);
                            if (last && chunk+1==chunks) batch_logits(d,batch,logits,false);
                            if (!last && !peer[i+1]) {
                                if (chunk && !links.wait(i,chunk-1,false)) return;
                                ck(cudaMemcpyAsync(d.outbound.get(),d.batch_state,bytes,cudaMemcpyDeviceToHost,d.stream),
                                   "download Ergo pipeline activations");
                            }
                            finish_batch_layers(d);
                            if (!last) links.mark(i,chunk,true);
                            // The activation handoff needs no KV from this GPU.
                            // Commit locally before reusing provisional rows.
                            commit_device(d,i,at,batch,taps);
                            d.sync();
                        }
                    } catch (...) {
                        links.abort();
                        throw;
                    }
                }));
            }
        } catch (...) {
            failure = std::current_exception();
            links.abort();
        }
        for (auto& worker : workers) {
            try { worker.get(); }
            catch (...) { if (!failure) failure = std::current_exception(); }
        }
        if (failure) {
            // A worker can leave on a cancelled link with kernels still queued.
            for (const auto& d : dev) {
                if (cudaSetDevice(d->id)==cudaSuccess) (void)cudaStreamSynchronize(d->stream);
            }
            std::rethrow_exception(failure);
        }
    }

    ExpertStats stats() const {
        ExpertStats total;
        for (const auto& d : dev) {
            total.hit += d->stat.hit;
            total.staged += d->stat.staged;
            total.bytes += d->stat.bytes;
            total.uploads += d->stat.uploads;
            total.cache_hits += d->stat.cache_hits;
            total.pp_cache_hits += d->stat.pp_cache_hits;
            total.pp_mxfp8_batches += d->stat.pp_mxfp8_batches;
            total.pp_route_checked+=d->stat.pp_route_checked;
            total.pp_route_id_diffs+=d->stat.pp_route_id_diffs;
            total.pp_route_gain_diffs+=d->stat.pp_route_gain_diffs;
            total.pp_swa_batches += d->stat.pp_swa_batches;
            total.pp_tiled_batches += d->stat.pp_tiled_batches;
            total.pp_device_routes += d->stat.pp_device_routes;
            total.pp_quant_batches += d->stat.pp_quant_batches;
            total.gpu_routed_layers += d->stat.gpu_routed_layers;
            total.pp_group_calls += d->stat.pp_group_calls;
            total.pp_group_rows += d->stat.pp_group_rows;
        }
        return total;
    }
};

Model::Model(const Pack& p, int ctx, uint64_t reserve, const std::vector<int>& s, const DraftPack* draft, int batch,
             ExpertProfile* profile, int cache_slots, int prefill_cache_slots, PrefillAttention attention, bool provision_pipeline,
             PrefillExperts experts, PrefillMxfp8 mxfp8, bool profile_residency, bool record_split, bool batch_draft_verification)
    : impl_(std::make_unique<Impl>(p,ctx,reserve,s,draft,batch,profile,cache_slots,prefill_cache_slots,attention,
                                  provision_pipeline,experts,mxfp8,profile_residency,record_split,batch_draft_verification)) {}
Model::~Model() = default;
void Model::step(int tok, int pos, std::span<float> logits, std::ostream* trace) { impl_->step(tok,pos,logits,trace); }
void Model::restore_logits(int pos, std::span<float> logits) { impl_->restore_logits(pos,logits); }
void Model::eval_batch(std::span<const int> tok, int pos, std::span<float> logits, bool all, std::ostream* trace) {
    impl_->eval_batch(tok,pos,logits,all,trace);
}
bool Model::has_prefill_pipeline() const { return impl_->pipeline; }
void Model::prefill_wave(std::span<const int> tok, int pos, std::span<float> logits) {
    impl_->prefill_wave(tok,pos,logits);
}
void Model::commit_batch(int prefix) { impl_->commit_batch(prefix); }
void Model::set_expert_phase(bool decode) {
    impl_->decode = decode;
    if (!decode) {
        impl_->tg_steps = 0;
        impl_->capture_token=false;
        auto& trace=impl_->split_trace;
        trace.steps=0;
        std::ranges::fill(trace.layers,TgSplitLayer{});
        std::ranges::fill(trace.edge_ms,0.);
    }
}
void Model::set_prefill_attention(PrefillAttention mode) { impl_->prefill_attention = mode; }
void Model::set_prefill_experts(PrefillExperts mode) { impl_->prefill_experts = mode; }
void Model::set_prefill_mxfp8(PrefillMxfp8 mode) { impl_->prefill_mxfp8 = mode; }
std::vector<Proposal> Model::propose(int token, int pos, int count, float min_confidence) {
    return impl_->propose(token,pos,count,min_confidence);
}
const Placement& Model::placement() const { return impl_->layout; }
ExpertStats Model::stats() const { return impl_->stats(); }
std::vector<ExpertStats> Model::stats_by_device() const {
    std::vector<ExpertStats> result;
    result.reserve(impl_->dev.size());
    for (const auto& d : impl_->dev) result.push_back(d->stat);
    return result;
}
void Model::write_tg_split(std::ostream& out) const {
    auto& t=impl_->split_trace;
    if (!t.steps) throw std::runtime_error("no ordinary TG steps to record");
    t.write(out,impl_->p);
}
void Model::set_decode_expert_up_reuse(bool enable) { impl_->decode_up_reuse = enable; }
void Model::memory_report(std::ostream& out) const { impl_->memory_report(out); }
} // namespace ergo
