#include "step5_model.hpp"
#include "step5_stage_cache.hpp"
#include "step5_prefill_cache.hpp"
#include "step5_expert_rank.hpp"
#include "step5_fast.cuh"
#include "step5_route.cuh"
#include "ds4_iq.cuh"
#include "ds4_gguf_cpu.hpp"
#include "mm3_os.hpp"
#include "ggml.h"
#include <cublas_v2.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <future>
#include <condition_variable>
#include <mutex>
#include <functional>
#include <queue>
#include <iostream>
#include <numeric>
#include <set>
#include <stdexcept>
#include <thread>

namespace step5 {
namespace iq = maya::ds4::gguf::iq;
namespace cpu = maya::ds4::gguf;

static void ck(cudaError_t v, const char* op) {
    if (v != cudaSuccess) throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(v));
}
static void blas(cublasStatus_t v, const char* op) {
    if (v != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(op) + ": cuBLAS error " + std::to_string(v));
}
#define CUDA(op) ck((op),#op)
#define BLAS(op) blas((op),#op)
constexpr uint64_t MiB = 1024*1024;
static unsigned grid(size_t n) { return unsigned((n+255)/256); }
static bool expert(const Tensor* t) { return t->shape.size()==3; }
static bool uses_layer_weight(const std::string& name,bool csa) { return csa||!name.starts_with("indexer."); }
constexpr uint64_t dense_partial_limit = 128*MiB;
static bool can_index_attention(const Layer& l) {
    return l.kv_heads==gpu::providers&&l.heads==gpu::providers*gpu::indexed_heads;
}
static uint64_t partial_row_bytes(const Layer& l,int tokens) {
    return uint64_t(l.heads)*(1+(tokens-1)/gpu::tile)*194*sizeof(float);
}

// Each allocation remembers its device. Allocation is lazy for scratch but bounded by its preflight budget.
struct Buffer {
    void* v = nullptr;
    size_t size = 0;
    int dev = -1;
    Buffer() = default;
    Buffer(Buffer&& b) noexcept : v(b.v),size(b.size),dev(b.dev) { b.v=nullptr;b.size=0; }
    Buffer& operator=(Buffer&&) = delete;
    ~Buffer() { clear(); }
    void clear() noexcept {
        if(v){cudaSetDevice(dev);cudaFree(v);v=nullptr;size=0;}
    }
    template<class T=uint8_t> T* use(size_t n) {
        size_t bytes=n*sizeof(T);
        if(bytes>size) {
            clear();
            CUDA(cudaGetDevice(&dev));
            CUDA(cudaMalloc(&v,bytes));
            size=bytes;
        }
        return static_cast<T*>(v);
    }
    template<class T=uint8_t> T* ptr() const { return static_cast<T*>(v); }
};

struct Mat {
    const Tensor* t = nullptr;
    const uint8_t* d = nullptr;
    explicit operator bool() const { return t && d; }
};

struct Work {int pos,layer,expert;};

struct MissUpload {
    uint8_t* host=nullptr;
    Buffer weights;
    cudaEvent_t ready=nullptr, consumed=nullptr;
    bool pending=false, used=false;

    bool allocate(int dev,size_t bytes) {
        weights.dev=dev;
        if(cudaMallocHost(reinterpret_cast<void**>(&host),bytes)==cudaSuccess&&
           cudaMalloc(&weights.v,bytes)==cudaSuccess&&
           cudaEventCreateWithFlags(&ready,cudaEventDisableTiming)==cudaSuccess){
            weights.size=bytes;return true;
        }
        (void)cudaGetLastError();clear();return false;
    }
    void clear() noexcept {
        if(ready){cudaEventDestroy(ready);ready=nullptr;}
        if(consumed){cudaEventDestroy(consumed);consumed=nullptr;}
        if(host){cudaFreeHost(host);host=nullptr;}
        weights.clear();
    }
    void wait_host() {
        if(pending)CUDA(cudaEventSynchronize(ready));
        pending=false;
    }
};

struct PrefillTimings {
    using Clock=std::chrono::steady_clock;
    static uint64_t ns(Clock::time_point t) {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-t).count();
    }
    uint64_t bubbles_in=0,bubbles_out=0,work=0,transfer=0,chunks=0,topk_checks=0,csa_groups=0;
    double score_ms=0,select_ms=0,attention_ms=0;
    uint64_t digest_groups=0,score_grows=0,dot_grows=0;
};

struct ExpertTiming {
    enum Phase { shared,resident,h2d,streamed,phase_count };
    struct Range { cudaEvent_t begin=nullptr,end=nullptr; Phase phase=shared; };
    std::vector<Range> ranges;
    std::array<double,phase_count> ms{};
    uint64_t samples=0,bytes=0,pinned_ns=0,pinned_wait_ns=0,route_ns=0,cpu_tail_ns=0;
    size_t used=0;
    bool active=false;

    ~ExpertTiming(){
        for(auto& r:ranges){
            if(r.begin)cudaEventDestroy(r.begin);
            if(r.end)cudaEventDestroy(r.end);
        }
    }
    void reset() {
        ms={};samples=bytes=pinned_ns=pinned_wait_ns=route_ns=cpu_tail_ns=0;used=0;active=false;
    }
    size_t begin(Phase phase,cudaStream_t stream) {
        if(!active)return SIZE_MAX;
        if(used==ranges.size())ranges.emplace_back();
        auto& range=ranges[used];
        if(!range.begin)CUDA(cudaEventCreate(&range.begin));
        if(!range.end)CUDA(cudaEventCreate(&range.end));
        range.phase=phase;
        CUDA(cudaEventRecord(range.begin,stream));
        return used++;
    }
    void end(size_t at,cudaStream_t stream) {
        if(at!=SIZE_MAX)CUDA(cudaEventRecord(ranges[at].end,stream));
    }
    void collect() {
        for(size_t i=0;i<used;++i){
            const auto& r=ranges[i];
            float elapsed=0;
            CUDA(cudaEventElapsedTime(&elapsed,r.begin,r.end));ms[r.phase]+=elapsed;
        }
        ++samples;used=0;active=false;
    }
};

struct Device {
    int id;
    cudaStream_t s=nullptr;
    cublasHandle_t handle=nullptr;
    std::map<std::string, Buffer> buffers;
    std::vector<float> transfer;
    std::vector<Work> routes;
    Counters stats;
    PrefillTimings prefill_times;
    ExpertTiming expert_times;
    uint64_t prefill_miss_base=0,prefill_cpu_base=0,prefill_gpu_base=0;
    std::vector<cudaEvent_t> csa_events;
    // Dedicated indexer workspaces. A cold benchmark can clear these without
    // touching KV, MoE caches, or the rest of the CUDA scratch.
    Buffer csa_scores,csa_dots;
    float* csa_workspace(bool dots,size_t elements) {
        auto& b=dots?csa_dots:csa_scores;
        if(elements>b.size/sizeof(float)){
            clear_graphs();
            ++(dots?prefill_times.dot_grows:prefill_times.score_grows);
            return b.use<float>(elements);
        }
        return b.ptr<float>();
    }
    void reset_csa_workspace() {
        set();
        clear_graphs();
        csa_scores.clear();csa_dots.clear();
    }
    void csa_event(size_t i) {
        while(csa_events.size()<=i){
            cudaEvent_t e;
            CUDA(cudaEventCreate(&e));
            try{csa_events.push_back(e);}
            catch(...){cudaEventDestroy(e);throw;}
        }
        CUDA(cudaEventRecord(csa_events[i],s));
    }
    void csa_finish(size_t count) {
        CUDA(cudaEventSynchronize(csa_events[count*3]));
        prefill_times.csa_groups+=count;
        for(size_t i=0;i<count;++i){
            float ms=0;
            CUDA(cudaEventElapsedTime(&ms,csa_events[3*i],csa_events[3*i+1]));prefill_times.score_ms+=ms;
            CUDA(cudaEventElapsedTime(&ms,csa_events[3*i+1],csa_events[3*i+2]));prefill_times.select_ms+=ms;
            CUDA(cudaEventElapsedTime(&ms,csa_events[3*i+2],csa_events[3*i+3]));prefill_times.attention_ms+=ms;
        }
    }
    std::vector<int> resident_routes;
    std::vector<int> resident_readback;
    std::array<MissUpload,2> misses;
    cudaStream_t miss_copy=nullptr;
    std::array<std::array<MissTune,kMissBands>,2> prefill_overlap_tune;
    std::array<MissTune,kMissBands> miss_tune;
    std::array<MissTune,kMissBands> stage_cache_tune;
    StageCacheIndex stage_cache_index;
    Buffer stage_cache;
    size_t stage_cache_stride=0;
    std::array<MissTune,kMissBands> prefill_cache_tune;
    PrefillCacheIndex prefill_index;
    Buffer prefill_cache;
    size_t prefill_cache_stride=0;
    cudaEvent_t route_ready=nullptr;
    float* route_host=nullptr;
    std::map<std::pair<int,uintptr_t>,cudaGraphExec_t> qkv_graphs;
    bool graph_failed=false;
    explicit Device(int id,size_t staging):id(id) {
        set();
        CUDA(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
        try {
            BLAS(cublasCreate(&handle)); BLAS(cublasSetStream(handle,s));
            if(staging && cudaMallocHost(reinterpret_cast<void**>(&route_host),staging)==cudaSuccess)
                CUDA(cudaEventCreateWithFlags(&route_ready,cudaEventDisableTiming));
            else if(staging)(void)cudaGetLastError(); // pageable path if the host cannot pin the small staging area
        }
        catch(...) {
            if(route_host)cudaFreeHost(route_host);
            if(handle)cublasDestroy(handle);
            cudaStreamDestroy(s);
            throw;
        }
    }
    ~Device(){
        set_noexcept();
        clear_graphs();
        for(auto event:csa_events)cudaEventDestroy(event);
        if(route_host){cudaStreamSynchronize(s);cudaFreeHost(route_host);}
        if(route_ready)cudaEventDestroy(route_ready);
        if(misses[0].host)cudaStreamSynchronize(s);
        if(miss_copy){cudaStreamSynchronize(miss_copy);cudaStreamDestroy(miss_copy);}
        for(auto& slot:misses)slot.clear();
        if(handle)cublasDestroy(handle);
        if(s)cudaStreamDestroy(s);
    }
    void set() const { CUDA(cudaSetDevice(id)); }
    void set_noexcept() const noexcept { cudaSetDevice(id); }
    void sync() { CUDA(cudaStreamSynchronize(s)); }
    void clear_graphs() noexcept {
        if(qkv_graphs.empty())return;
        cudaStreamSynchronize(s);
        for(auto [_,exec]:qkv_graphs)cudaGraphExecDestroy(exec);
        qkv_graphs.clear();
    }
    template<class T=float> T* get(const char* key,size_t n) {
        auto& b=buffers[key];
        if(n*sizeof(T)>b.size)clear_graphs();
        return b.use<T>(n);
    }
    template<class Fn> void qkv_graph(std::pair<int,uintptr_t> key,const Fn& launch) {
        if(graph_failed){launch();return;}
        if(auto it=qkv_graphs.find(key);it!=qkv_graphs.end()){
            CUDA(cudaGraphLaunch(it->second,s));
            ++stats.graph_replays;
            return;
        }
        // Capture kernel launches only. Scratch pointers are stable until
        // a future allocation grows, at which point we invalidate the graphs.
        if(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal)!=cudaSuccess){
            (void)cudaGetLastError();graph_failed=true;launch();return;
        }
        cudaGraph_t graph=nullptr;
        try{launch();}
        catch(...){
            cudaStreamEndCapture(s,&graph);
            if(graph)cudaGraphDestroy(graph);
            throw;
        }
        const auto status=cudaStreamEndCapture(s,&graph);
        cudaGraphExec_t exec=nullptr;
        const bool ok=status==cudaSuccess && graph &&
            cudaGraphInstantiate(&exec,graph,0)==cudaSuccess;
        if(graph)cudaGraphDestroy(graph);
        if(!ok){(void)cudaGetLastError();graph_failed=true;launch();return;}
        try{qkv_graphs.emplace(key,exec);}
        catch(...){cudaGraphExecDestroy(exec);throw;}
        CUDA(cudaGraphLaunch(exec,s));
    }
    void prepare_misses(size_t bytes) {
        set();
        misses[0].allocate(id,bytes);
    }
    void prepare_prefill_overlap(size_t bytes,size_t keep) {
        if(!misses[0].host||!bytes)return;
        size_t free,total;CUDA(cudaMemGetInfo(&free,&total));
        if(free<keep+bytes)return;
        if(misses[1].allocate(id,bytes)&&
           cudaStreamCreateWithFlags(&miss_copy,cudaStreamNonBlocking)==cudaSuccess&&
           cudaEventCreateWithFlags(&misses[0].consumed,cudaEventDisableTiming)==cudaSuccess&&
           cudaEventCreateWithFlags(&misses[1].consumed,cudaEventDisableTiming)==cudaSuccess)return;
        (void)cudaGetLastError();
        if(miss_copy){cudaStreamDestroy(miss_copy);miss_copy=nullptr;}
        if(misses[0].consumed){cudaEventDestroy(misses[0].consumed);misses[0].consumed=nullptr;}
        misses[1].clear();
    }
    void reset_miss_slots() noexcept {
        for(auto& slot:misses)slot.pending=slot.used=false;
    }
    void prepare_stage_cache(size_t budget,size_t slot_bytes) {
        if(!misses[0].host||!budget||!slot_bytes||slot_bytes>misses[0].weights.size)return;
        set();
        const size_t stride=(slot_bytes+255)&~size_t(255);
        const size_t slots=budget/stride;
        if(slots<2)return;
        const size_t bytes=slots*stride;
        size_t free,total;CUDA(cudaMemGetInfo(&free,&total));
        if(free<bytes+512*MiB)return;
        const auto status=cudaMalloc(&stage_cache.v,bytes);
        if(status==cudaErrorMemoryAllocation){(void)cudaGetLastError();return;}
        CUDA(status);
        stage_cache.dev=id;stage_cache.size=bytes;stage_cache_stride=stride;
        stage_cache_index.size(slots);
    }
    void prepare_prefill_cache(size_t budget,size_t slot_bytes,std::span<const int> missing) {
        prefill_index.configure(missing,0); // tracing is available without a GPU cache
        if(!misses[0].host||!budget||!slot_bytes||slot_bytes>misses[0].weights.size)return;
        set();
        const size_t stride=(slot_bytes+255)&~size_t(255);
        size_t free,total;CUDA(cudaMemGetInfo(&free,&total));
        constexpr size_t keep=512*MiB;
        if(free<=keep)return;
        prefill_index.configure(missing,int(std::min(budget,free-keep)/stride));
        const size_t bytes=size_t(prefill_index.slots())*stride;
        if(!bytes)return;
        const auto status=cudaMalloc(&prefill_cache.v,bytes);
        if(status==cudaErrorMemoryAllocation){(void)cudaGetLastError();prefill_index.configure(missing,0);return;}
        CUDA(status);
        prefill_cache.dev=id;prefill_cache.size=bytes;prefill_cache_stride=stride;
    }
    void upload(void* d,const void* h,size_t n) { CUDA(cudaMemcpyAsync(d,h,n,cudaMemcpyHostToDevice,s)); }
    void download(void* h,const void* d,size_t n) { CUDA(cudaMemcpyAsync(h,d,n,cudaMemcpyDeviceToHost,s));sync(); }
    void device_copy(void* d,const void* src,size_t n) { CUDA(cudaMemcpyAsync(d,src,n,cudaMemcpyDeviceToDevice,s)); }
    void from(Device& src,float* dst,const float* x,size_t n) {
        if(&src==this){set();device_copy(dst,x,n*sizeof(float));return;}
        src.set();src.sync();set();
        int peer=0;CUDA(cudaDeviceCanAccessPeer(&peer,id,src.id));
        if(peer) { CUDA(cudaMemcpyPeerAsync(dst,id,x,src.id,n*sizeof(float),s)); }
        else {
            transfer.resize(n);src.set();src.download(transfer.data(),x,n*sizeof(float));
            set();upload(dst,transfer.data(),n*sizeof(float));
            // The reusable host staging row remains live until the upload completes.
            sync();
        }
    }
    void mm_index(Mat m,const float* x,float* y,int batch) {
        if(m.t->type != 30){mm(m,x,y,batch);return;}
        const int k=m.t->shape[0],n=m.t->shape[1];
        auto* xb=get<__nv_bfloat16>("xbf",size_t(k)*batch);
        gpu::to_bf16<<<grid(size_t(k)*batch),256,0,s>>>(x,xb,size_t(k)*batch);
        constexpr float one=1,zero=0;
        BLAS(cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,n,batch,k,&one,m.d,CUDA_R_16BF,k,
            xb,CUDA_R_16BF,k,&zero,y,CUDA_R_32F,n,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
    }
    void mm(Mat m,const float* x,float* y,int batch) {
        const int k=m.t->shape[0],n=m.t->shape[1],type=m.t->type;
        constexpr float one=1,zero=0;
        if(type==0){
            BLAS(cublasSgemm(handle,CUBLAS_OP_T,CUBLAS_OP_N,n,batch,k,&one,
                 reinterpret_cast<const float*>(m.d),k,x,k,&zero,y,n));
            return;
        }
        if(type==30 || type==1){
            auto* weights=get("float_weights",size_t(k)*std::min(n,256));
            for(int i=0;i<n;i+=256){
                const int b=std::min(n-i,256);
                const auto* w=reinterpret_cast<const uint16_t*>(m.d+size_t(i)*m.t->row_bytes);
                if(type==30)gpu::narrow_to_f32<true><<<grid(size_t(b)*k),256,0,s>>>(w,weights,size_t(b)*k);
                else gpu::narrow_to_f32<false><<<grid(size_t(b)*k),256,0,s>>>(w,weights,size_t(b)*k);
                BLAS(cublasSgemm(handle,CUBLAS_OP_T,CUBLAS_OP_N,b,batch,k,&one,weights,k,x,k,&zero,y+i,n));
            }
            return;
        }
        if(batch<8){
            auto* q=get<int8_t>("xq",size_t(k)*batch);
            auto* d=get("xd",size_t(k/32)*batch);
            gpu::quant_act<<<dim3(k/32,batch),32,0,s>>>(x,q,d,k);
            iq::MvJob j{m.d,m.t->row_bytes,type,k,n,batch,q,d,y,size_t(n)};
            if (!iq::mv(&j,1,s)) throw std::runtime_error("unsupported Step-5 quant GEMV");
        } else {
            auto* xh=get<__half>("xhalf",size_t(k)*batch);
            auto* w=get<__half>("whalf",size_t(k)*256);
            gpu::to_f16<<<grid(size_t(k)*batch),256,0,s>>>(x,xh,size_t(k)*batch);
            for(int i=0;i<n;i+=256){
                const int b=std::min(n-i,256);
                if (!iq::f16_rows(type,m.d+size_t(i)*m.t->row_bytes,k,b,(uint16_t*)w,k,s))
                    throw std::runtime_error("unsupported Step-5 quant GEMM");
                BLAS(cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,b,batch,k,&one,w,CUDA_R_16F,k,
                     xh,CUDA_R_16F,k,&zero,y+i,CUDA_R_32F,n,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
            }
        }
        CUDA(cudaPeekAtLastError());
    }
};

struct LayerState {
    const Layer* l=nullptr;
    int id=0, device=0, slots=0, index_rows=0;
    bool q8=false;
    Buffer dense, k, v, kz, summary, pool, device_slots;
    std::map<std::string,Mat> mats;
    std::vector<int> by_expert, resident;
    std::vector<uint64_t> visits, batch_visits;
    bool batch_rank=false;
    std::vector<float> recent;
    size_t expert_bytes=0;
    const Tensor* we[3]{};
    Mat mat(const char* name) const {
        auto it=mats.find(name);return it==mats.end()?Mat{}:it->second;
    }
    const float* fp(const char* name) const { return reinterpret_cast<const float*>(mat(name).d); }
    uint8_t* slot(int i) const {return pool.ptr()+size_t(i)*expert_bytes;}
    void load_expert(Device& g,int id,int slot_id) {
        auto* p=slot(slot_id);
        for(auto* t:we){
            const auto bytes=t->bytes/t->shape[2];
            g.upload(p,t->data+bytes*id,bytes);p+=bytes;
        }
        const int old=resident[slot_id];
        if(old>=0)by_expert[old]=-1;
        by_expert[id]=slot_id;resident[slot_id]=id;
    }
    void load(Device& g,const Pack& pack,int keep,int ctx,int chunk,bool use_q8,bool csa) {
        q8=use_q8;
        size_t all=0;
        for(auto& [name,t]:l->weights)if(!expert(t)&&uses_layer_weight(name,csa))all+=(t->bytes+255)&~size_t(255);
        auto* d=dense.use(all);
        for(auto& [name,t]:l->weights)if(!expert(t)&&uses_layer_weight(name,csa)){
            g.upload(d,t->data,t->bytes);
            if(name=="indexer.proj.weight" && t->type==0){
                const size_t n=t->bytes/sizeof(float);
                auto* f=reinterpret_cast<float*>(d);
                gpu::round_bf16<<<grid(n),256,0,g.s>>>(f,f,n);
            }
            mats[name]={t,d};d+=(t->bytes+255)&~size_t(255);
        }
        const int row=q8?204:384;
        slots=l->sliding?std::min(ctx,pack.window+chunk+3):ctx;
        k.use(size_t(slots)*l->kv_heads*row);v.use(size_t(slots)*l->kv_heads*row);
        if(csa&&!l->sliding){
            index_rows=csa_index_rows(ctx,chunk);
            kz.use<__nv_bfloat16>(size_t(index_rows)*2*gpu::ix_dim);
            summary.use<__half>(size_t(ctx/gpu::region)*gpu::ix_dim);
        }
        if(l->moe){
            for(int i=0;i<3;++i) {
                we[i]=l->get(i==0?"ffn_gate_exps.weight":i==1?"ffn_up_exps.weight":"ffn_down_exps.weight");
                expert_bytes+=we[i]->bytes/pack.experts;
            }
            const auto order=resident_experts(visits,batch_rank?std::span<const uint64_t>(batch_visits):
                                               std::span<const uint64_t>{},keep);
            by_expert.assign(pack.experts,-1);resident.assign(keep,-1);
            pool.use(size_t(keep)*expert_bytes);
            for(int i=0;i<keep;++i)load_expert(g,order[i],i);
            if(keep==pack.experts)
                g.upload(device_slots.use<int>(by_expert.size()),by_expert.data(),by_expert.size()*sizeof(int));
        }
        g.sync();
        // Keep only CPU-resident ranges mapped in RSS after the VRAM uploads complete.
        for(const auto& [_,t]:l->weights)if(!expert(t))mm3::os::drop_mapped(t->data,t->bytes);
        if(keep){
            for(const auto* t:we){
                const size_t bytes=t->bytes/pack.experts;
                for(int i=0;i<pack.experts;){
                    if(by_expert[i]<0){++i;continue;}
                    int end=i+1;
                    while(end<pack.experts&&by_expert[end]>=0)++end;
                    mm3::os::drop_mapped(t->data+bytes*i,bytes*(end-i));
                    i=end;
                }
            }
        }
    }
};

static void decode_row(const Tensor& t,int index,float* y) {
    const auto* p=t.data+t.row_bytes*index;
    const auto* traits=ggml_get_type_traits(static_cast<ggml_type>(t.type));
    if(t.type==0)std::memcpy(y,p,t.row_bytes);
    else if(traits && traits->to_float)traits->to_float(p,y,t.shape[0]);
    else throw std::runtime_error("unsupported embedding row");
}
static int argmax(const std::vector<float>& logits) {
    return int(std::max_element(logits.begin(),logits.end())-logits.begin());
}

class CpuLane {
    std::mutex mutex;
    std::condition_variable work;
    std::queue<std::packaged_task<void()>> jobs;
    std::vector<std::thread> threads;
    bool closed=false;
public:
    explicit CpuLane(int n) {
        try {
            for(int i=0;i<n;++i)threads.emplace_back([this]{
                for(;;){
                    std::packaged_task<void()> fn;
                    {
                        std::unique_lock lock(mutex);
                        work.wait(lock,[&]{return closed||!jobs.empty();});
                        if(jobs.empty())return;
                        fn=std::move(jobs.front());jobs.pop();
                    }
                    fn();
                }
            });
        } catch(...) {stop();throw;}
    }
    void stop() noexcept {
        {std::lock_guard lock(mutex);closed=true;}
        work.notify_all();
        for(auto& t:threads)if(t.joinable())t.join();
    }
    ~CpuLane(){stop();}
    template<class F> std::future<void> submit(F&& f) {
        std::packaged_task<void()> fn(std::forward<F>(f));
        auto done=fn.get_future();
        {std::lock_guard lock(mutex);jobs.push(std::move(fn));}
        work.notify_one();
        return done;
    }
};
struct JoiningJobs {
    std::vector<std::future<void>> tasks;
    ~JoiningJobs(){for(auto& t:tasks)if(t.valid())t.wait();}
    void get(){for(auto& t:tasks)t.get();}
};

struct Route { int token,id; float w; };
struct Model::Impl {
    const Pack& p;
    Options o;
    std::vector<std::unique_ptr<Device>> cards;
    std::vector<LayerState> layers;
    Buffer out, output_norm, draft_head, draft_norm;
    Mat lm, dlm;
    const Tensor* draft_tokens=nullptr;
    int headdev=0,batch=0,first=0,cpu_threads=1;
    uint64_t profile_id=0;
    std::unique_ptr<CpuLane> lane;
    std::vector<float> hhost,prev_h,media;
    std::vector<Work> pending;
    uint64_t writes=0,swaps=0,mtp_prefill_rows=0,mtp_prefill_pipeline=0;
    uint64_t mtp_decode_kv_head_rows=0;
    int mtp_warm_from=0;
    bool prompt_batch=false,batch_profile_dirty=false;
    bool stage_cache_active=false,prefill_cache_active=false,trace_prefill_experts=false,prefill_overlap_active=false;
    bool profile_prefill=false,profile_csa=false,block_topk=false,verify_topk=false;
    bool packed_queries=false,hash_regions=false;
    bool reserve_csa_workspace=true,report_csa_workspace=false;
    int prefill_end=0;
    int pipeline_depth=2,profile_experts=0;
    int last_commit=0,draft_pos=0,decodes=0;
    float* hidden=nullptr;

    Impl(const Pack& pack,const Options& options):p(pack),o(options) {
        if(o.context<1||o.context>p.context||o.chunk<3||o.chunk>1024||o.reserve_mib<256)
            throw std::runtime_error("invalid context, chunk (3..1024), or VRAM reserve (>=256 MiB)");
        if(o.drafting&&!p.has_mtp)throw std::runtime_error("drafting requires all three MTP blocks");
        int all=0; CUDA(cudaGetDeviceCount(&all));
        if(o.gpus.empty())for(int i=0;i<all;++i)o.gpus.push_back(i);
        if(o.batch_profile_gpu < -1 || (o.batch_profile_gpu>=0 &&
           (o.batch_profile.empty()||std::find(o.gpus.begin(),o.gpus.end(),o.batch_profile_gpu)==o.gpus.end())))
            throw std::runtime_error("--expert-batch-gpu needs a batch profile and a selected CUDA device");
        if(!o.profile.empty()&&!o.batch_profile.empty()&&
           (std::filesystem::weakly_canonical(o.profile)==std::filesystem::weakly_canonical(o.batch_profile)||
            (std::filesystem::exists(o.profile)&&std::filesystem::exists(o.batch_profile)&&
             std::filesystem::equivalent(o.profile,o.batch_profile))))
            throw std::runtime_error("the Step-5 batch profile must be separate from the visit profile");
        std::set<int> unique;
        std::vector<DeviceRoom> rooms;
        std::vector<LayerCost> costs;
        int n=p.trunk+(o.drafting?p.mtp:0);
        uint64_t draft_cost=0, max_expert=0, dense_partials=0;
        const bool csa=!o.dense_attention;
        int max_width=std::max(2*p.embd,4096);
        for(int i=0;i<n;++i){
            auto& l=p.layers[i];
            max_width=std::max({max_width,l.ff,l.heads*192});
            LayerCost c{cache_bytes(p,l,o.context,o.chunk,o.uses_q8(l.sliding),csa),0,l.moe?p.experts:0};
            for(auto& [name,t]:l.weights){
                if(expert(t))c.expert+=t->bytes/p.experts;
                else if(uses_layer_weight(name,csa))c.fixed+=(t->bytes+255)&~size_t(255);
            }
            if(!csa&&!l.sliding){
                const auto row=partial_row_bytes(l,o.context);
                dense_partials=std::max(dense_partials,std::max(row,std::min(row*o.chunk,dense_partial_limit)));
            }
            max_expert=std::max(max_expert,c.expert);
            // One CUDA allocation per layer cache and weight group, plus allocator granularity.
            c.fixed+=4*MiB;
            if(i<p.trunk)costs.push_back(c);
            else { if(l.moe)throw std::runtime_error("this Step-5 MTP runtime supports dense MTP blocks");draft_cost+=c.fixed; }
        }
        uint64_t head=p.get("output.weight").bytes+p.get("output_norm.weight").bytes;
        if(o.drafting){
            if(auto* t=p.find("draft.output.weight"))draft_cost+=t->bytes;
            if(auto* t=p.find("draft.output_norm.weight"))draft_cost+=t->bytes;
        }
        // Attention's tiled partials are the largest activation allocation. Score GEMMs are
        // sliced to <= 8 queries, so their scratch depends on context but not the prompt chunk.
        const uint64_t miss_slot=o.misses!=MissMode::cpu&&max_expert<=32*MiB?max_expert:0;
        const uint64_t partials=std::max(uint64_t(o.chunk)*128*17*194*4,dense_partials);
        const uint64_t work=192*MiB+miss_slot+partials+uint64_t(o.chunk)*(max_width*18ull+uint64_t(p.used)*(p.embd*4+6144))+
                            (csa?uint64_t(o.context/gpu::region)*csa_query_slice*(gpu::providers+gpu::ix_heads)*sizeof(float):0);
        for(int id:o.gpus){
            if(id<0||id>=all||!unique.insert(id).second)throw std::runtime_error("invalid or duplicate GPU ID");
            CUDA(cudaSetDevice(id));
            size_t free,total;CUDA(cudaMemGetInfo(&free,&total));
            cudaDeviceProp prop{};CUDA(cudaGetDeviceProperties(&prop,id));
            if(prop.major<8)throw std::runtime_error("Step-5 requires CUDA compute capability 8.0 or newer");
            const uint64_t reserved=work+uint64_t(o.reserve_mib)*MiB+
                (id==o.gpus.back()?head+draft_cost:0);
            if(free<=reserved)throw std::runtime_error("GPU "+std::to_string(id)+" cannot reserve Step-5 workspace");
            rooms.push_back({free-reserved,double(prop.multiProcessorCount)});
            std::fprintf(stderr,"INFO Step-5 GPU %d %s, free %.1f GiB, planning budget %.1f GiB\n",
                         id,prop.name,double(free)/(1ull<<30),double(rooms.back().free)/(1ull<<30));
        }
        const auto plan=place(costs,rooms,o.layer_starts);
        for(size_t d=0;d<rooms.size();++d){
            int start=-1,end=-1,on=0,off=0;uint64_t bytes=0;
            for(int i=0;i<p.trunk;++i)if(plan[i].device==int(d)){
                if(start<0)start=i;
                end=i;on+=plan[i].residents; off+=costs[i].count-plan[i].residents;
                bytes+=costs[i].fixed+plan[i].residents*costs[i].expert;
            }
            std::fprintf(stderr,"INFO Step-5 GPU %d: layers %d..%d, %.2f GiB, experts VRAM %d CPU %d\n",
                         o.gpus[d],start,end,double(bytes)/(1ull<<30),on,off);
        }
        if(o.dry_run)return;
        cpu_threads=o.threads?o.threads:std::max(1u,std::thread::hardware_concurrency()/2);
        cpu_threads=std::min(cpu_threads,64);
        bool has_cpu=false;
        for(int i=0;i<p.trunk;++i)has_cpu|=costs[i].count>plan[i].residents;
        if(has_cpu)lane=std::make_unique<CpuLane>(cpu_threads);
        profile_id=p.identity();
        headdev=int(o.gpus.size())-1;
        const size_t route_bytes=o.route_overlap ? size_t(o.chunk)*(p.experts+p.embd)*sizeof(float) : 0;
        const uint64_t ram=mm3::os::ram_avail();
        const size_t stage=ram>=route_bytes*o.gpus.size()+256*MiB ? route_bytes : 0;
        for(int id:o.gpus)cards.emplace_back(std::make_unique<Device>(id,stage));
        // Bound pinned RAM to one serial slot and at most one extra prefill slot per mixed GPU.
        const bool overlap_room=o.prefill_overlap&&ram>=512*MiB+(stage+2*miss_slot)*cards.size();
        if(miss_slot && ram>=512*MiB+miss_slot*cards.size()){
            std::vector<bool> mixed(cards.size());
            for(int i=0;i<p.trunk;++i)if(costs[i].count>plan[i].residents)mixed[plan[i].device]=true;
            for(size_t d=0;d<cards.size();++d)if(mixed[d])cards[d]->prepare_misses(miss_slot);
        }
        layers.resize(n);
        for(int i=0;i<n;++i){
            auto& l=layers[i];l.id=i;l.l=&p.layers[i];l.device=i<p.trunk?plan[i].device:headdev;
            if(l.l->moe){
                l.visits.assign(p.experts,0);l.recent.assign(p.experts,0);
                if(!o.batch_profile.empty())l.batch_visits.assign(p.experts,0);
                l.batch_rank=o.drafting&&!o.batch_profile.empty()&&i<p.trunk&&plan[i].residents<p.experts&&
                    (o.batch_profile_gpu<0||o.gpus[l.device]==o.batch_profile_gpu);
            }
        }
        load_profile(o.profile, kVisitProfile, &LayerState::visits, "expert profile");
        load_profile(o.batch_profile, kBatchProfile, &LayerState::batch_visits, "expert batch profile");
        for(int i=0;i<n;++i){
            auto& l=layers[i];auto& g=*cards[l.device];g.set();
            l.load(g,p,i<p.trunk?plan[i].residents:0,o.context,o.chunk,o.uses_q8(l.l->sliding),csa);
            if(i%8==0||i==n-1)std::fprintf(stderr,"INFO Step-5 loading layer %d/%d\n",i+1,n);
        }
        auto& hd=*cards[headdev];hd.set();
        auto upload=[&](Buffer& b,const Tensor* t)->Mat{
            if(!t)return {};
            auto* dst=b.use(t->bytes);hd.upload(dst,t->data,t->bytes);return {t,dst};
        };
        lm=upload(out,&p.get("output.weight"));
        upload(output_norm,&p.get("output_norm.weight"));
        if(o.drafting){
            dlm=upload(draft_head,p.find("draft.output.weight"));
            upload(draft_norm,p.find("draft.output_norm.weight"));
            draft_tokens=p.find("draft.token_embd.weight");
        }
        std::vector<size_t> stage_slot_bytes(cards.size());
        for(int i=0;i<p.trunk;++i)
            if(costs[i].count>plan[i].residents)
                stage_slot_bytes[plan[i].device]=std::max(stage_slot_bytes[plan[i].device],size_t(costs[i].expert));
        for(size_t d=0;d<cards.size();++d){
            auto& g=cards[d];
            g->set();g->sync();
            if(const auto* t=p.find("rope_freqs.weight"))g->upload(g->get<uint8_t>("rope",t->bytes),t->data,t->bytes);
            g->sync();
            if(o.drafting&&o.stage_cache_mib>0&&o.reserve_mib>=o.stage_cache_mib+512)
                g->prepare_stage_cache(size_t(o.stage_cache_mib)*MiB,stage_slot_bytes[d]);
            // Take the optional prefill cache from the remaining reserve. Do
            // not change resident expert quotas or the existing decode cache.
            const size_t reserve=size_t(o.reserve_mib)*MiB, margin=512*MiB+g->stage_cache.size;
            const size_t room=reserve>margin?reserve-margin:0;
            std::vector<int> missing(p.trunk,0);
            for(int i=0;i<p.trunk;++i)if(plan[i].device==int(d))missing[i]=costs[i].count-plan[i].residents;
            g->prepare_prefill_cache(std::min(room,size_t(o.prefill_cache_mib)*MiB),stage_slot_bytes[d],missing);
            // Keep the placement and both cache quotas unchanged. Only provision the
            // optional second slot if workspace plus 256 MiB still fit beside it.
            if(overlap_room)g->prepare_prefill_overlap(stage_slot_bytes[d],work+256*MiB);
        }
    }

    static constexpr uint64_t kVisitProfile=0x315046584535ull;
    static constexpr uint64_t kBatchProfile=0x3148435441423553ull;  // S5BATCH1
    using Counts=std::vector<uint64_t> LayerState::*;
    void load_profile(const std::filesystem::path& file,uint64_t magic,Counts member,const char* name) {
        if(file.empty())return;
        std::ifstream in(file,std::ios::binary);
        uint64_t header[4]{};
        if(!in.read(reinterpret_cast<char*>(header),sizeof(header))||header[0]!=magic||
           header[1]!=profile_id||header[2]!=uint64_t(p.trunk)||header[3]!=uint64_t(p.experts))return;
        std::vector<std::vector<uint64_t>> counts(p.trunk);
        for(int i=0;i<p.trunk;++i)if(layers[i].l->moe){
            auto& row=counts[i];row.resize(p.experts);
            if(!in.read(reinterpret_cast<char*>(row.data()),row.size()*sizeof(uint64_t)))return;
        }
        for(int i=0;i<p.trunk;++i)if(layers[i].l->moe)layers[i].*member=std::move(counts[i]);
        std::fprintf(stderr,"INFO Step-5 loaded %s %s\n",name,file.string().c_str());
    }
    void write_profile(const std::filesystem::path& file,uint64_t magic,Counts member) const {
        std::filesystem::create_directories(file.parent_path().empty()?".":file.parent_path());
        auto tmp=file;tmp+=".tmp";
        std::ofstream out(tmp,std::ios::binary|std::ios::trunc);
        uint64_t header[4]{magic,profile_id,uint64_t(p.trunk),uint64_t(p.experts)};
        out.write(reinterpret_cast<const char*>(header),sizeof(header));
        for(int i=0;i<p.trunk;++i)if(layers[i].l->moe){
            const auto& row=layers[i].*member;
            out.write(reinterpret_cast<const char*>(row.data()),row.size()*sizeof(uint64_t));
        }
        out.close();
        if(!out)throw std::runtime_error("cannot save Step-5 expert profile");
        std::filesystem::rename(tmp,file);
    }
    void save() {
        if(!o.learn||layers.empty())return;
        if(!o.profile.empty())write_profile(o.profile,kVisitProfile,&LayerState::visits);
        if(batch_profile_dirty){
            write_profile(o.batch_profile,kBatchProfile,&LayerState::batch_visits);
            batch_profile_dirty=false;
        }
    }

    void norm(Device& g,const float* x,const float* w,float* y,int rows,int d,bool bf16_in=false,bool bf16_out=false) {
        gpu::norm<<<rows,256,0,g.s>>>(x,w,y,d,p.eps,bf16_in,bf16_out);
    }
    void mlp(Device& g,Mat a,Mat b,Mat c,const float* x,float* y,int rows,float clamp) {
        const size_t n=size_t(rows)*a.t->shape[1];
        auto* gate=g.get("ffn.gate",n);auto* up=g.get("ffn.up",n);
        g.mm(a,x,gate,rows);g.mm(b,x,up,rows);
        gpu::activation<<<grid(n),256,0,g.s>>>(gate,up,gate,n,clamp);
        g.mm(c,gate,y,rows);
    }
    void store_kv(Device& g,LayerState& l,float* k,const float* v,int rows,int pos,const float* freq=nullptr) {
        const int K=l.l->kv_heads;
        gpu::rope<<<rows*K,128,0,g.s>>>(k,192,K,l.l->rope,pos,l.l->theta,freq);
        gpu::store_kv<<<rows*K,192,0,g.s>>>(k,l.k.ptr(),pos,l.slots,K,l.q8);
        gpu::store_kv<<<rows*K,192,0,g.s>>>(v,l.v.ptr(),pos,l.slots,K,l.q8);
    }
    void draft_kv(Device& g,LayerState& l,const float* x,int rows,int pos) {
        const int K=l.l->kv_heads,e=p.embd;
        auto* normed=g.get("norm",size_t(rows)*e);
        auto* k=g.get("k",size_t(rows)*K*192);
        auto* v=g.get("v",size_t(rows)*K*192);
        norm(g,x,l.fp("attn_norm.weight"),normed,rows,e,false,o.bf16_boundaries);
        g.mm(l.mat("attn_k.weight"),normed,k,rows);
        g.mm(l.mat("attn_v.weight"),normed,v,rows);
        if(const auto* knorm=l.fp("attn_k_norm.weight"))norm(g,k,knorm,k,rows*K,192);
        store_kv(g,l,k,v,rows,pos); // MTP layers always use sliding attention and plain RoPE.
    }
    void attn(Device& g,LayerState& l,float* x,int rows,int pos) {
        const int H=l.l->heads,K=l.l->kv_heads,e=p.embd;
        auto* normed=g.get("norm",size_t(rows)*e);
        auto* q=g.get("q",size_t(rows)*H*192);
        auto* k=g.get("k",size_t(rows)*K*192);
        auto* v=g.get("v",size_t(rows)*K*192);
        auto* a=g.get("attn",size_t(rows)*H*192);
        const Mat wq=l.mat("attn_q.weight"),wk=l.mat("attn_k.weight"),wv=l.mat("attn_v.weight");
        const auto* qnorm=l.fp("attn_q_norm.weight");
        const auto* knorm=l.fp("attn_k_norm.weight");
        if(o.graphs&&rows<=4&&wq.t->type==8&&wk.t->type==8&&wv.t->type==8){
            auto* xq=g.get<int8_t>("qkv.xq",size_t(4)*e);
            auto* xd=g.get("qkv.xd",size_t(4)*e/32);
            const iq::MvJob jobs[]{
                {wq.d,wq.t->row_bytes,8,e,H*192,rows,xq,xd,q,size_t(H)*192},
                {wk.d,wk.t->row_bytes,8,e,K*192,rows,xq,xd,k,size_t(K)*192},
                {wv.d,wv.t->row_bytes,8,e,K*192,rows,xq,xd,v,size_t(K)*192}
            };
            g.qkv_graph({4*l.id+rows-1,reinterpret_cast<uintptr_t>(x)},[&]{
                norm(g,x,l.fp("attn_norm.weight"),normed,rows,e,false,o.bf16_boundaries);
                gpu::quant_act<<<dim3(e/32,rows),32,0,g.s>>>(normed,xq,xd,e);
                if(!iq::mv(jobs,3,g.s))throw std::runtime_error("Step-5 QKV graph projection failed");
                if(qnorm)norm(g,q,qnorm,q,rows*H,192);
                if(knorm)norm(g,k,knorm,k,rows*K,192);
            });
        }else{
            norm(g,x,l.fp("attn_norm.weight"),normed,rows,e,false,o.bf16_boundaries);
            g.mm(wq,normed,q,rows);g.mm(wk,normed,k,rows);g.mm(wv,normed,v,rows);
            if(qnorm)norm(g,q,qnorm,q,rows*H,192);
            if(knorm)norm(g,k,knorm,k,rows*K,192);
        }
        const float* freq=nullptr;
        if(!l.l->sliding && p.find("rope_freqs.weight"))freq=g.buffers.at("rope").ptr<float>();
        gpu::rope<<<rows*H,128,0,g.s>>>(q,192,H,l.l->rope,pos,l.l->theta,freq);
        store_kv(g,l,k,v,rows,pos,freq);
        if(!l.l->sliding&&o.dense_attention){
            // Full causal attention has context-dependent scratch. Bound it by slicing queries,
            // but never truncate the keys. A single query may exceed the cap at very long context.
            const auto row=partial_row_bytes(*l.l,pos+rows);
            const int batch=int(std::clamp<uint64_t>(dense_partial_limit/row,1,rows));
            for(int s=0;s<rows;s+=batch){
                const int b=std::min(batch,rows-s);
                attention(g,l,q+size_t(s)*H*192,a+size_t(s)*H*192,nullptr,b,pos+s);
                ++g.stats.dense_attention_calls;
            }
        }else if(!l.l->sliding){
            auto* ix=g.get("ix.input",size_t(rows)*e);
            auto* ik=g.get("ix.key",size_t(rows)*256);
            auto* iz=g.get("ix.z",size_t(rows)*256);
            gpu::round_bf16<<<grid(size_t(rows)*e),256,0,g.s>>>(normed,ix,size_t(rows)*e);
            g.mm_index(l.mat("indexer.k_proj.weight"),ix,ik,rows);
            g.mm_index(l.mat("indexer.z_proj.weight"),ix,iz,rows);
            gpu::index_norm_rope<<<rows,256,0,g.s>>>(
                ik,l.fp("indexer.k_norm.weight"),l.fp("indexer.k_norm.bias"),pos,1,p.eps,l.l->theta,true);
            gpu::store_index<<<rows,256,0,g.s>>>(ik,iz,l.kz.ptr<__nv_bfloat16>(),pos,l.index_rows);
            const int r0=pos/gpu::region,r1=(pos+rows)/gpu::region;
            if(r1>r0)gpu::summarize<<<r1-r0,256,0,g.s>>>(l.kz.ptr<__nv_bfloat16>(),l.summary.ptr<__half>(),r0,l.index_rows);
            // Match Dense even when a microbatch straddles the first pruned query.
            const int direct=std::clamp((gpu::budget+1)*gpu::region-pos,0,rows);
            if(direct)attention(g,l,q,a,nullptr,direct,pos);
            if(direct<rows){
                auto* iq=g.get("ix.query",size_t(rows)*4096);
                auto* weights=g.get("ix.weight",size_t(rows)*16);
                auto* ih=g.get<__half>("ix.proxy",size_t(rows)*4096);
                g.mm_index(l.mat("indexer.q_proj.weight"),ix,iq,rows);
                g.mm(l.mat("indexer.proj.weight"),ix,weights,rows);
                gpu::index_norm_rope<<<rows*16,256,0,g.s>>>(
                    iq,l.fp("indexer.q_norm.weight"),nullptr,pos,16,p.eps,l.l->theta,false);
                gpu::query_proxy<<<grid(size_t(rows)*4096),256,0,g.s>>>(iq,ih,size_t(rows)*4096);
                constexpr float one=1,zero=0;
                const bool timed=profile_csa&&prompt_batch&&((pos/o.chunk)%8==0);
                size_t sample=0;
                const bool fused=o.fused_csa&&rows>=32;
                const bool reserve=prompt_batch&&reserve_csa_workspace;
                float* scores=nullptr;
                float* dots=nullptr;
                if(reserve){
                    // Reserve against the actual prompt, not the configured
                    // maximum context. Kernels retain each slice's stride.
                    const int end=std::min(o.context,std::max(prefill_end,pos+rows));
                    scores=g.csa_workspace(false,csa_workspace_elements(end,gpu::providers));
                    if(!fused)dots=g.csa_workspace(true,csa_workspace_elements(end,gpu::ix_heads));
                }
                for(int s=direct;s<rows;s+=csa_query_slice){
                    int b=std::min(csa_query_slice,rows-s),nr=(pos+s+b-1)/gpu::region;
                    if(!reserve)scores=g.csa_workspace(false,size_t(nr)*b*gpu::providers);
                    auto* ids=g.get<int>("ix.ids",size_t(b)*4*gpu::selected);
                    if(timed&&!sample)g.csa_event(0);
                    if(fused){
                        gpu::fused_scores<<<dim3((nr+15)/16,(b+3)/4),128,0,g.s>>>(
                            ih+size_t(s)*4096,weights+size_t(s)*16,l.summary.ptr<__half>(),scores,nr,b,pos+s);
                        ++g.stats.fused_batches;
                    }else{
                        if(!reserve)dots=g.csa_workspace(true,size_t(nr)*b*gpu::ix_heads);
                        BLAS(cublasGemmEx(g.handle,CUBLAS_OP_T,CUBLAS_OP_N,nr,b*16,256,&one,l.summary.ptr(),
                            CUDA_R_16F,256,ih+size_t(s)*4096,CUDA_R_16F,256,&zero,dots,CUDA_R_32F,nr,
                            CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
                        gpu::reduce_scores<<<grid(size_t(nr)*b*4),256,0,g.s>>>(
                            dots,weights+size_t(s)*16,l.summary.ptr<__half>(),scores,nr,b,pos+s);
                    }
                    if(timed)g.csa_event(sample*3+1);
                    const bool fast=prompt_batch&&block_topk&&(pos+s)/gpu::region>=1024&&nr<=4096;
                    if(fast){
                        if(nr<=2048)gpu::select_regions_block<8><<<b*4,256,0,g.s>>>(scores,ids,nr,pos+s);
                        else gpu::select_regions_block<16><<<b*4,256,0,g.s>>>(scores,ids,nr,pos+s);
                    }else gpu::select_regions<<<b*4,256,0,g.s>>>(scores,ids,nr,pos+s,b);
                    if(timed)g.csa_event(sample*3+2);
                    if(fast&&verify_topk){
                        const size_t n=size_t(b)*4*gpu::selected;
                        auto* reference=g.get<int>("ix.ref_ids",n);
                        auto* errors=g.get<int>("ix.check",1);
                        gpu::select_regions<<<b*4,256,0,g.s>>>(scores,reference,nr,pos+s,b);
                        gpu::compare_regions<<<grid(n),256,0,g.s>>>(ids,reference,errors,n);
                        ++g.prefill_times.topk_checks;
                    }
                    // Keep the sampled timing phases free from diagnostic hashing.
                    if(hash_regions&&prompt_batch&&!timed){
                        auto* digest=g.get<unsigned long long>("ix.digest",1);
                        gpu::hash_selected_rows<<<b*gpu::providers,256,0,g.s>>>(ids,digest,pos+s,l.id);
                        g.prefill_times.digest_groups+=b*gpu::providers;
                    }
                    ++g.stats.csa_select_calls;
                    attention(g,l,q+size_t(s)*H*192,a+size_t(s)*H*192,ids,b,pos+s);
                    if(timed)g.csa_event(++sample*3);
                }
                if(sample)g.csa_finish(sample);
            }
        } else attention(g,l,q,a,nullptr,rows,pos);
        if(auto gate=l.mat("attn_gate.weight")){
            auto* w=g.get("attn.head_gate",size_t(rows)*H);
            g.mm(gate,normed,w,rows);
            gpu::attn_gate<<<grid(size_t(rows)*H*192),256,0,g.s>>>(a,w,size_t(rows)*H*192,192);
        }
        auto* y=g.get("layer.result",size_t(rows)*e);
        g.mm(l.mat("attn_output.weight"),a,y,rows);
        gpu::add<<<grid(size_t(rows)*e),256,0,g.s>>>(x,y,size_t(rows)*e);
    }
    void attention(Device& g,LayerState& l,const float* q,float* out,const int* ids,int rows,int pos) {
        int count=l.l->sliding?std::min(p.window,pos+rows):ids?gpu::selected:pos+rows;
        const int heads=l.l->heads,kv=l.l->kv_heads;
        // llama.cpp uses indexed MMA on selected CSA rows, not dense or sliding windows.
        const bool fast=o.indexed&&ids&&can_index_attention(*l.l);
        const int tile=fast?gpu::indexed_tile:gpu::tile,tiles=(count+tile-1)/tile;
        const size_t groups=size_t(rows)*heads*tiles;
        auto* exp=g.get("attn.partial",groups*192);auto* scale=g.get("attn.stats",groups*2);
        const int window=l.l->sliding?p.window:0;
        if(fast){
            const dim3 blocks(kv,tiles,rows);
            if(prompt_batch&&packed_queries){
                const size_t words=size_t(rows)*heads*gpu::indexed_dim/2;
                auto* query=g.get<uint32_t>("ix.packed_q",words);
                gpu::prepare_indexed_queries<<<grid(words),256,0,g.s>>>(q,query,words);
                if(l.q8)gpu::indexed_attention<true,gpu::indexed_tile,true><<<blocks,gpu::indexed_warps*32,0,g.s>>>(
                    query,l.k.ptr(),l.v.ptr(),ids,exp,scale,pos,l.slots,tiles);
                else gpu::indexed_attention<false,gpu::indexed_tile,true><<<blocks,gpu::indexed_warps*32,0,g.s>>>(
                    query,l.k.ptr(),l.v.ptr(),ids,exp,scale,pos,l.slots,tiles);
                ++g.stats.csa_packed_calls;
            }else if(l.q8)gpu::indexed_attention<true><<<blocks,gpu::indexed_warps*32,0,g.s>>>(
                q,l.k.ptr(),l.v.ptr(),ids,exp,scale,pos,l.slots,tiles);
            else gpu::indexed_attention<false><<<blocks,gpu::indexed_warps*32,0,g.s>>>(
                q,l.k.ptr(),l.v.ptr(),ids,exp,scale,pos,l.slots,tiles);
            ++g.stats.indexed_calls;
        }else gpu::attention<<<(groups+3)/4,128,0,g.s>>>(q,l.k.ptr(),l.v.ptr(),ids,exp,scale,pos,rows,heads,
                       kv,l.slots,window,tiles,l.q8);
        if(tiles<=gpu::attention_merge_short_tiles)
            gpu::attention_merge<<<rows*heads,192,0,g.s>>>(exp,scale,out,tiles,
                fast?gpu::indexed_softmax_ftz:-INFINITY);
        else
            gpu::attention_merge_long<<<rows*heads,192,0,g.s>>>(exp,scale,out,tiles);
    }

    struct TokenPlan {
        unsigned long long* ptr;
        int *bounds,*order,*groups,*map;
        float* weight;
    };
    TokenPlan token_plan(Device& g,int entries) {
        return {g.get<unsigned long long>("route.ptr",entries),g.get<int>("route.bounds",entries+1),
                g.get<int>("route.indices",entries),g.get<int>("route.n",1),
                g.get<int>("route.map",entries),g.get("route.weight",entries)};
    }
    bool can_group(const LayerState& l) const {
        return o.grouped&&p.used==8&&p.embd%256==0&&l.l->ff%256==0&&
               iq::expert_supported(l.we[0]->type)&&iq::expert_supported(l.we[1]->type)&&
               iq::down_supported(l.we[2]->type);
    }
    void token_experts(Device& g,LayerState& l,TokenPlan t,const float* x,float* y,
                       int rows,int groups,int group_rows,bool partial) {
        const int e=p.embd,ff=l.l->ff,E=p.experts,entries=rows*8;
        auto* q=g.get<int8_t>("route.q",size_t(rows)*e);
        auto* d=g.get("route.d",size_t(rows)*e/32);
        auto* h=g.get("route.h",size_t(entries)*ff);
        auto* hq=g.get<int8_t>("route.hq",size_t(entries)*ff);
        auto* hd=g.get("route.hd",size_t(entries)*ff/32);
        auto* v=g.get("route.out",size_t(entries)*e);
        if(partial)CUDA(cudaMemsetAsync(h,0,size_t(entries)*ff*sizeof(float),g.s));
        gpu::quant_act<<<dim3(e/32,rows),32,0,g.s>>>(x,q,d,e);
        iq::Args a;
        a.grp_ptr=t.ptr;a.grp_start=t.bounds;a.grp_ent=t.order;a.n_groups=t.groups;
        a.tr[1]=l.we[0]->bytes/E;
        a.tr[2]=a.tr[1]+l.we[1]->bytes/E;
        a.n_embd=e;a.n_ff=ff;a.limit=-l.l->expert_clamp;
        a.tg=l.we[0]->type;a.tu=l.we[1]->type==a.tg?0:l.we[1]->type;a.td=l.we[2]->type;
        a.h=h;a.xq=q;a.xd=d;a.part=v;
        if(!iq::gate_up(a,groups,group_rows,g.s))throw std::runtime_error("Step-5 grouped token gate/up failed");
        gpu::quant_act<<<dim3(ff/32,entries),32,0,g.s>>>(h,hq,hd,ff);
        a.hq=hq;a.hd=hd;
        if(!iq::down(a,groups,group_rows,g.s))throw std::runtime_error("Step-5 grouped token down failed");
        gpu::sum_routes<<<grid(size_t(rows)*e),256,0,g.s>>>(y,v,t.weight,t.map,rows,e,8);
    }

    bool moe_token(Device& g,LayerState& l,const std::vector<std::vector<Route>>& grouped,
                   const float* x,float* y,int rows) {
        const int entries=rows*8;
        std::vector<unsigned long long> addresses;
        std::vector<int> bounds{0},order,map(entries,-1),count(rows);
        std::vector<float> weight(entries);
        int largest=0;
        for(int id:l.resident){
            const auto& group=grouped[id];
            if(group.empty())continue;
            addresses.push_back(reinterpret_cast<unsigned long long>(l.slot(l.by_expert[id])));
            largest=std::max(largest,int(group.size()));
            for(const auto& r:group){
                int j=r.token*8+count[r.token]++;
                order.push_back(j);map[j]=j;weight[j]=r.w;
            }
            bounds.push_back(int(order.size()));
        }
        if(addresses.empty())return true;
        const int n=addresses.size();
        auto plan=token_plan(g,entries);
        g.upload(plan.ptr,addresses.data(),n*sizeof(*plan.ptr));
        g.upload(plan.bounds,bounds.data(),bounds.size()*sizeof(int));
        g.upload(plan.order,order.data(),order.size()*sizeof(int));
        g.upload(plan.groups,&n,sizeof(int));
        g.upload(plan.map,map.data(),map.size()*sizeof(int));
        g.upload(plan.weight,weight.data(),weight.size()*sizeof(float));
        token_experts(g,l,plan,x,y,rows,n,largest,int(order.size())<entries);
        g.sync();  // host descriptors above are still in use
        return true;
    }

    void route_resident(Device& g,LayerState& l,const float* logits,const float* x,float* y,int rows) {
        const int entries=rows*8;
        // Only accepted/committed rows are learned later, in one readback per GPU.
        int* picks=nullptr;
        if(o.learn){
            picks=g.get<int>("route.history",size_t(p.trunk)*32)+g.resident_routes.size()*32;
            g.resident_routes.push_back(l.id);
        }else picks=g.get<int>("route.picks",32);
        auto* picked_w=g.get("route.picked_w",32);
        auto plan=token_plan(g,entries);
        gpu::select_experts<<<rows,256,0,g.s>>>(logits,l.fp("exp_probs_b.bias"),p.experts,p.expert_scale,
                                             p.normalize_experts,picks,picked_w);
        gpu::group_resident<<<1,32,0,g.s>>>(picks,picked_w,l.device_slots.ptr<int>(),l.pool.ptr(),l.expert_bytes,
            entries,plan.ptr,plan.bounds,plan.order,plan.groups,plan.map,plan.weight);
        token_experts(g,l,plan,x,y,rows,entries,rows,false);
        g.stats.gpu+=entries;
        ++g.stats.gpu_routed;
    }

    bool moe_grouped(Device& g,LayerState& l,const std::vector<std::vector<Route>>& grouped,
                     const float* x,float* y,int rows) {
        const int e=p.embd, ff=l.l->ff, E=p.experts;
        if(!can_group(l))return false;
        if(rows<=4)return moe_token(g,l,grouped,x,y,rows);
        int maximum=0;
        std::vector<int> bounds{0}, tokens;
        std::vector<float> weight;
        for(int id:l.resident){
            const auto& group=grouped[id];
            maximum=std::max(maximum,int(group.size()));
            for(const auto& r:group){tokens.push_back(r.token);weight.push_back(r.w);}
            bounds.push_back(int(tokens.size()));
        }
        if(tokens.empty())return true;
        const int n=tokens.size();
        auto* b=g.get<int>("routes.bounds",bounds.size());
        auto* idx=g.get<int>("routes.tokens",n);
        auto* w=g.get("routes.weight",n);
        auto* out=g.get("routes.output",size_t(n)*e);
        auto* h=g.get<__half>("routes.hidden",size_t(n)*ff);
        g.upload(b,bounds.data(),bounds.size()*sizeof(int));
        g.upload(idx,tokens.data(),n*sizeof(int));
        g.upload(w,weight.data(),n*sizeof(float));
        iq::SetArgs a;
        a.wbase=l.pool.ptr();
        a.stride=l.expert_bytes;
        a.tr[1]=l.we[0]->bytes/E;
        a.tr[2]=a.tr[1]+l.we[1]->bytes/E;
        a.bounds=b;
        a.max_rows=maximum;
        a.n_exp=l.resident.size();
        a.n_embd=e;
        a.n_ff=ff;
        a.limit=-l.l->expert_clamp; // the shared kernel's post-SiLU clamp
        a.xf=x;
        a.idx=idx;
        a.ldx=e;
        a.h=reinterpret_cast<uint16_t*>(h);
        a.ldo=ff;
        a.tg=l.we[0]->type;
        a.tu=l.we[0]->type==l.we[1]->type?0:l.we[1]->type;
        a.td=l.we[2]->type;
        if(a.tu)a.graw=g.get("routes.gate",size_t(n)*ff);
        // The small expert groups use dot kernels; busy groups share dequantized tiles.
        if(!iq::set_gate_up(a,g.s))
            throw std::runtime_error("Step-5 grouped gate/up failed");
        a.xf=nullptr;
        a.idx=nullptr;
        a.xh=a.h;
        a.h=nullptr;
        a.ldx=ff;
        a.ldo=e;
        a.y=out;
        if(!iq::set_down(a,g.s))
            throw std::runtime_error("Step-5 grouped down failed");
        // Gather at most eight routed contributions per token without global atomics.
        std::vector<int> map(size_t(rows)*p.used,-1);
        std::vector<int> count(rows,0);
        for(int i=0;i<n;++i)map[size_t(tokens[i])*p.used+count[tokens[i]]++]=i;
        auto* route_map=g.get<int>("routes.map",map.size());
        g.upload(route_map,map.data(),map.size()*sizeof(int));
        gpu::sum_routes<<<grid(size_t(rows)*e),256,0,g.s>>>(y,out,w,route_map,rows,e,p.used);
        g.sync();
        return true;
    }

    bool prefill_cache_for(const Device& g,const LayerState& l) const {
        return prompt_batch&&prefill_cache_active&&g.prefill_index.holds_layer(l.id)&&l.expert_bytes<=g.prefill_cache_stride;
    }

    PrefillCacheIndex::Batch plan_prefill_misses(Device& g,LayerState& l,
        const std::vector<std::vector<Route>>& grouped,bool cache,int pos,int rows) {
        if(!prompt_batch||!(prefill_cache_active||trace_prefill_experts))return {};
        std::vector<uint16_t> uses(p.experts);
        for(int id=0;id<p.experts;++id)if(l.by_expert[id]<0)uses[id]=uint16_t(grouped[id].size());
        auto plan=g.prefill_index.batch(l.id,pos,rows,uses,cache,trace_prefill_experts);
        g.stats.prefill_expert_reads+=plan.requested;
        g.stats.prefill_expert_repeats+=plan.adjacent;
        g.stats.prefill_expert_repeat_bytes+=uint64_t(plan.adjacent)*l.expert_bytes;
        return plan;
    }

    void upload_miss(Device& g,const LayerState& l,int id,MissUpload& slot,uint8_t* dst,bool pipe) {
        auto& timing=g.expert_times;
        using Clock=PrefillTimings::Clock;
        auto at=timing.active?Clock::now():Clock::time_point{};
        slot.wait_host(); // do not overwrite pinned data until its preceding H2D is done
        if(timing.active){timing.pinned_wait_ns+=PrefillTimings::ns(at);at=Clock::now();}
        auto* host=slot.host;
        for(const auto* t:l.we){
            const size_t bytes=t->bytes/p.experts;
            std::memcpy(host,t->data+size_t(id)*bytes,bytes);host+=bytes;
        }
        if(timing.active){timing.pinned_ns+=PrefillTimings::ns(at);timing.bytes+=l.expert_bytes;}
        const auto stream=pipe?g.miss_copy:g.s;
        // A transient device slot cannot be overwritten before the last GEMM
        // using it. Cache destinations are distinct from current hits/fills.
        if(pipe&&dst==slot.weights.ptr()&&slot.used)CUDA(cudaStreamWaitEvent(stream,slot.consumed,0));
        const auto span=timing.begin(ExpertTiming::h2d,stream);
        CUDA(cudaMemcpyAsync(dst,slot.host,l.expert_bytes,cudaMemcpyHostToDevice,stream));
        timing.end(span,stream);
        CUDA(cudaEventRecord(slot.ready,stream));slot.pending=true;
        g.stats.miss_bytes+=l.expert_bytes;
    }

    struct MissFlight {
        Device& g;
        bool enabled;
        int cursor=0,id=-1,issued=0;
        uint8_t* dst=nullptr;
        MissUpload& head() const { return g.misses[(issued-1)%2]; }
        ~MissFlight() {
            if(!enabled)return;
            // Keep both streams and pinned buffers safe if a layer throws after
            // its early copy, before the normal consumption and synchronization.
            cudaStreamSynchronize(g.s);cudaStreamSynchronize(g.miss_copy);
            g.reset_miss_slots();
        }
    };
    void queue_prefill_miss(MissFlight& flight,const LayerState& l,
        const std::vector<std::vector<Route>>& grouped,const PrefillCacheIndex::Batch& plan) {
        flight.id=-1;
        auto& g=flight.g;
        for(int& id=flight.cursor;id<p.experts;){
            const int next=id++;
            if(grouped[next].empty()||l.by_expert[next]>=0)continue;
            const auto where=plan.access.empty()?PrefillCacheIndex::Access{}:plan.access[next];
            if(where.hit)continue;
            auto& slot=g.misses[flight.issued%2];
            flight.dst=where.slot<0?slot.weights.ptr():g.prefill_cache.ptr()+size_t(where.slot)*g.prefill_cache_stride;
            upload_miss(g,l,next,slot,flight.dst,true);
            flight.id=next;
            if(flight.issued++==0)++g.stats.prefill_overlap_batches;
            ++g.stats.prefill_overlap_uploads;
            break;
        }
    }

    void stream_misses(Device& g,LayerState& l,const std::vector<std::vector<Route>>& grouped,
                       const float* normed,float* y,int rows,const PrefillCacheIndex::Batch& plan,MissFlight& flight) {
        const int e=p.embd,E=p.experts;
        auto* gx=g.get("expert.in",size_t(rows)*e);auto* gy=g.get("expert.out",size_t(rows)*e);
        for(int id=0;id<E;++id){
            const auto& group=grouped[id];
            if(group.empty()||l.by_expert[id]>=0)continue;
            auto& serial=g.misses[0];
            auto* weights=serial.weights.ptr();
            bool hit=false;
            const auto access=plan.access.empty()?PrefillCacheIndex::Access{}:plan.access[id];
            if(access.slot>=0){
                weights=g.prefill_cache.ptr()+size_t(access.slot)*g.prefill_cache_stride;
                hit=access.hit;
                if(hit){++g.stats.prefill_cache_hits;g.stats.prefill_cache_saved+=l.expert_bytes;}
                else ++g.stats.prefill_cache_fills;
            }else if(stage_cache_active&&!prompt_batch&&g.stage_cache_index.slots()&&l.expert_bytes<=g.stage_cache_stride){
                const auto where=g.stage_cache_index.touch(l.id,id);
                hit=where.hit;
                weights=g.stage_cache.ptr()+where.slot*g.stage_cache_stride;
                if(hit){++g.stats.stage_cache_hits;g.stats.stage_cache_saved+=l.expert_bytes;}
                else ++g.stats.stage_cache_fills;
            }
            if(!hit){
                if(flight.enabled){
                    if(flight.id!=id)throw std::logic_error("Step-5 prefill upload order mismatch");
                    weights=flight.dst;
                    CUDA(cudaStreamWaitEvent(g.s,flight.head().ready,0));
                }else upload_miss(g,l,id,serial,weights,false);
            }
            Mat mats[3];
            for(int j=0;j<3;++j){
                auto* t=l.we[j];
                mats[j]={t,weights};weights+=t->bytes/E;
            }
            const auto span=g.expert_times.begin(ExpertTiming::streamed,g.s);
            for(size_t r=0;r<group.size();++r)g.device_copy(gx+r*e,normed+size_t(group[r].token)*e,e*sizeof(float));
            mlp(g,mats[0],mats[1],mats[2],gx,gy,int(group.size()),l.l->expert_clamp);
            for(size_t r=0;r<group.size();++r)
                gpu::add<<<grid(e),256,0,g.s>>>(y+size_t(group[r].token)*e,gy+r*e,e,group[r].w);
            g.expert_times.end(span,g.s);
            if(flight.enabled&&!hit){
                auto& slot=flight.head();
                if(flight.dst==slot.weights.ptr()){
                    CUDA(cudaEventRecord(slot.consumed,g.s));slot.used=true;
                }
                // Queue the next cold expert behind the current kernels, on a
                // different stream. Cache hits need no transfer and can proceed.
                queue_prefill_miss(flight,l,grouped,plan);
            }
        }
        g.sync();g.reset_miss_slots();flight.enabled=false;
    }

    void moe(Device& g,LayerState& l,const float* normed,float* y,int rows,int pos) {
        auto& timing=g.expert_times;
        timing.active=prompt_batch&&profile_experts&&((pos/o.chunk)%profile_experts==0);
        const int e=p.embd,E=p.experts,used=p.used,ff=l.l->ff;
        auto* logits=g.get("router",size_t(rows)*E);
        g.mm(l.mat("ffn_gate_inp.weight"),normed,logits,rows);
        const size_t ns=size_t(rows)*E,ne=size_t(rows)*e;
        const bool overlap=g.route_ready!=nullptr,can_miss=int(l.resident.size())<E;
        std::vector<float> scores;
        float* score_rows=g.route_host;
        auto shared=[&]{
            const auto span=timing.begin(ExpertTiming::shared,g.s);
            mlp(g,l.mat("ffn_gate_shexp.weight"),l.mat("ffn_up_shexp.weight"),l.mat("ffn_down_shexp.weight"),
                normed,y,rows,l.l->shared_clamp);
            timing.end(span,g.s);
        };
        if(o.gpu_router&&rows<=4&&rows==batch&&pos==first&&!can_miss&&can_group(l)){
            shared();
            const auto span=timing.begin(ExpertTiming::resident,g.s);
            route_resident(g,l,logits,normed,y,rows);
            timing.end(span,g.s);
            if(timing.active){g.sync();timing.collect();}
            return;
        }
        if(overlap){
            CUDA(cudaMemcpyAsync(score_rows,logits,ns*sizeof(float),cudaMemcpyDeviceToHost,g.s));
            if(can_miss)CUDA(cudaMemcpyAsync(score_rows+ns,normed,ne*sizeof(float),cudaMemcpyDeviceToHost,g.s));
            CUDA(cudaEventRecord(g.route_ready,g.s));
            shared();
            CUDA(cudaEventSynchronize(g.route_ready));
        }else{
            scores.resize(ns);score_rows=scores.data();
            g.download(score_rows,logits,ns*sizeof(float));
        }
        using Clock=PrefillTimings::Clock;
        const auto route_started=timing.active?Clock::now():Clock::time_point{};
        std::vector<std::vector<Route>> grouped(E);
        const auto* bias=l.l->get("exp_probs_b.bias");
        std::vector<int> ids(E);
        int missing=0,missing_experts=0;
        const bool track_batches=l.batch_rank&&o.learn&&o.drafting&&!prompt_batch;
        if(track_batches)batch_profile_dirty=true;
        for(int i=0;i<rows;++i){
            float* s=score_rows+size_t(i)*E;
            for(int j=0;j<E;++j)s[j]=1.f/(1.f+std::exp(-s[j]));
            std::iota(ids.begin(),ids.end(),0);
            auto score=[&](int id){float b=0;if(bias)std::memcpy(&b,bias->data+sizeof(float)*id,sizeof(float));return s[id]+b;};
            std::partial_sort(ids.begin(),ids.begin()+used,ids.end(),[&](int a,int b){
                const float va=score(a),vb=score(b);
                return va==vb?a<b:va>vb;
            });
            float sum=0;for(int j=0;j<used;++j)sum+=s[ids[j]];
            for(int j=0;j<used;++j){
                const int id=ids[j];
                if(o.learn)g.routes.push_back({pos+i,l.id,id});
                Route r{i,id,p.expert_scale*s[id]/(p.normalize_experts?std::max(sum,0.00006103515625f):1.f)};
                if(l.by_expert[id]<0){
                    ++missing;
                    if(grouped[id].empty())++missing_experts;
                }else ++g.stats.gpu;
                if(track_batches&&grouped[id].empty()&&l.batch_visits[id]<UINT64_MAX)++l.batch_visits[id];
                grouped[id].push_back(r);
            }
        }
        if(timing.active)timing.route_ns+=PrefillTimings::ns(route_started);
        if(prompt_batch&&prefill_cache_active)g.prefill_index.advance(pos,o.chunk);
        const int band=miss_band(rows,missing,missing_experts);
        const bool cache=prefill_cache_for(g,l);
        const bool pipe=prompt_batch&&prefill_overlap_active&&g.miss_copy&&l.expert_bytes<=g.misses[1].weights.size;
        auto& miss_tune=pipe?g.prefill_overlap_tune[cache?1:0]:cache?g.prefill_cache_tune:
            stage_cache_active&&!prompt_batch&&g.stage_cache_index.slots()&&l.expert_bytes<=g.stage_cache_stride
            ?g.stage_cache_tune:g.miss_tune;
        auto* tune=o.misses==MissMode::automatic&&band>=0&&g.misses[0].host?&miss_tune[band]:nullptr;
        const bool to_gpu=missing&&g.misses[0].host&&l.expert_bytes<=g.misses[0].weights.size&&
                         (o.misses==MissMode::gpu||(tune&&tune->use_gpu()));
        const bool has_cpu=missing&&!to_gpu;
        if(has_cpu){g.stats.cpu+=missing;++g.stats.miss_cpu_batches;}
        if(to_gpu){g.stats.gpu+=missing;g.stats.miss_gpu_rows+=missing;++g.stats.miss_gpu_batches;}
        // Both branches end with a completed layer result. Time the critical path,
        // including overlap, host accumulation and PCIe, not isolated GEMV latency.
        const auto begun=tune?Clock::now():Clock::time_point{};
        std::vector<float> hx,hy,result;
        const float* cpu_input=nullptr;
        std::vector<Route> misses;
        JoiningJobs workers;
        if(has_cpu){
            hy.assign(ne,0);
            if(overlap)cpu_input=score_rows+ns;
            else{
                hx.resize(ne);
                g.download(hx.data(),normed,ne*sizeof(float));
                cpu_input=hx.data();
            }
            for(int id=0;id<E;++id)if(l.by_expert[id]<0)
                misses.insert(misses.end(),grouped[id].begin(),grouped[id].end());
            result.resize(misses.size()*size_t(e));
            const unsigned jobs=std::min<size_t>(cpu_threads,misses.size());
            workers.tasks.reserve(jobs);
            for(unsigned j=0;j<jobs;++j)workers.tasks.push_back(lane->submit([&,j,jobs]{
                std::vector<float> a(ff),b(ff);
                std::vector<uint64_t> activation(size_t(std::max(e,ff)));
                for(size_t r=j;r<misses.size();r+=jobs){
                    const auto route=misses[r];
                    auto product=[&](int which,const float* src,float* dst,int k,int n){
                        auto* t=l.we[which];
                        const int typ=cpu::iq_cpu_act_type(t->type);
                        cpu::iq_cpu_quant(typ,src,k,activation.data());
                        const void* act=activation.data();
                        auto* weight=t->data+(t->bytes/E)*route.id;
                        cpu::iq_cpu_rows(t->type,weight,t->row_bytes,k,&act,1,&dst,0,n);
                    };
                    product(0,cpu_input+size_t(route.token)*e,a.data(),e,ff);
                    product(1,cpu_input+size_t(route.token)*e,b.data(),e,ff);
                    for(int k=0;k<ff;++k){
                        float sw=a[k]/(1.f+std::exp(-a[k])),lim=l.l->expert_clamp;
                        a[k]=lim>0?std::min(sw,lim)*std::clamp(b[k],-lim,lim):sw*b[k];
                    }
                    product(2,a.data(),result.data()+r*e,ff,e);
                }
            }));
        }
        PrefillCacheIndex::Batch prefill;
        MissFlight ahead{g,pipe&&to_gpu};
        if(to_gpu){
            prefill=plan_prefill_misses(g,l,grouped,cache,pos,rows);
            if(ahead.enabled)queue_prefill_miss(ahead,l,grouped,prefill);
        }
        if(!overlap)shared();
        const auto resident_span=timing.begin(ExpertTiming::resident,g.s);
        auto* gx=g.get("expert.in",size_t(rows)*e);auto* gy=g.get("expert.out",size_t(rows)*e);
        if(!moe_grouped(g,l,grouped,normed,y,rows))for(int id=0;id<E;++id){
            const auto& group=grouped[id];if(group.empty()||l.by_expert[id]<0)continue;
            Mat mats[3];auto* w=l.slot(l.by_expert[id]);
            for(int j=0;j<3;++j){mats[j]={l.we[j],w};w+=l.we[j]->bytes/E;}
            for(size_t r=0;r<group.size();++r)g.device_copy(gx+r*e,normed+size_t(group[r].token)*e,e*sizeof(float));
            mlp(g,mats[0],mats[1],mats[2],gx,gy,int(group.size()),l.l->expert_clamp);
            for(size_t r=0;r<group.size();++r)
                gpu::add<<<grid(e),256,0,g.s>>>(y+size_t(group[r].token)*e,gy+r*e,e,group[r].w);
        }
        timing.end(resident_span,g.s);
        if(to_gpu)stream_misses(g,l,grouped,normed,y,rows,prefill,ahead);
        if(has_cpu){
            const auto wait=timing.active?Clock::now():Clock::time_point{};
            workers.get();
            for(size_t r=0;r<misses.size();++r)
                for(int i=0;i<e;++i)hy[size_t(misses[r].token)*e+i]+=misses[r].w*result[r*e+i];
            auto* buf=g.get("expert.cpu",hy.size());g.upload(buf,hy.data(),hy.size()*sizeof(float));
            gpu::add<<<grid(hy.size()),256,0,g.s>>>(y,buf,hy.size());g.sync();
            if(timing.active)timing.cpu_tail_ns+=PrefillTimings::ns(wait);
        }
        if(tune){
            const auto us=std::chrono::duration<double,std::micro>(Clock::now()-begun).count();
            (to_gpu?tune->gpu:tune->cpu).note(us,rows);
        }
        if(timing.active){g.sync();timing.collect();}
    }
    void layer(Device& g,LayerState& l,float* x,int rows,int pos) {
        attn(g,l,x,rows,pos);
        const size_t ne=size_t(rows)*p.embd;
        auto* normed=g.get("norm",ne),*y=g.get("layer.result",ne);
        norm(g,x,l.fp("ffn_norm.weight"),normed,rows,p.embd,false,o.bf16_boundaries);
        if(l.l->moe)moe(g,l,normed,y,rows,pos);
        // The GGUF shared/dense clamp also applies to the non-MoE FFN layers.
        else mlp(g,l.mat("ffn_gate.weight"),l.mat("ffn_up.weight"),l.mat("ffn_down.weight"),normed,y,rows,l.l->shared_clamp);
        gpu::add<<<grid(ne),256,0,g.s>>>(x,y,ne);
        CUDA(cudaPeekAtLastError());
    }

    void gather_draft(Device& g,const float* x,int offset,int rows) {
        if(!o.drafting){g.sync();return;}
        // For skipped prompt chunks preserve only the target hidden row that seeds the next chunk.
        const int skip=first+offset+rows<=mtp_warm_from?rows-1:0;
        const size_t e=p.embd;
        g.download(hhost.data()+size_t(offset+skip)*e,x+size_t(skip)*e,size_t(rows-skip)*e*sizeof(float));
    }

    void pipeline(const float* embeddings,int count,int start) {
        const int e=p.embd,ch=o.chunk;
        // Each GPU advances through chunks in order, which keeps its own KV causal.
        // Transfer buffers are limited to one activation per boundary.
        std::vector<std::vector<float>> handoff(cards.size()-1);
        for(auto& h:handoff)h.resize(size_t(ch)*e);
        std::vector<int> sent(cards.size()-1,-1),read(cards.size()-1,-1);
        std::mutex lock;
        std::condition_variable cv;
        bool failed=false;
        std::vector<std::future<void>> workers;
        try {
            for(size_t d=0;d<cards.size();++d)workers.push_back(std::async(std::launch::async,[&,d]{
                try {
                    auto& g=*cards[d];g.set();
                    const bool timed=profile_prefill;
                    using Clock=PrefillTimings::Clock;
                    auto stamp=[&]{return timed?Clock::now():Clock::time_point{};};
                    for(int i=0,offset=0;offset<count;++i,offset+=ch){
                        const int n=std::min(ch,count-offset);
                        auto* x=g.get("state",size_t(n)*e);
                        if(d==0)g.upload(x,embeddings+size_t(offset)*e,size_t(n)*e*sizeof(float));
                        else{
                            auto before=stamp();
                            std::unique_lock g_lock(lock);
                            cv.wait(g_lock,[&]{return failed||sent[d-1]==i;});
                            if(failed)return;
                            if(timed){g.prefill_times.bubbles_in+=PrefillTimings::ns(before);before=stamp();}
                            g.upload(x,handoff[d-1].data(),size_t(n)*e*sizeof(float));
                            // The pageable staging buffer may be written again as soon as the copy completes.
                            g.sync();
                            read[d-1]=i;
                            cv.notify_all();
                            if(timed)g.prefill_times.transfer+=PrefillTimings::ns(before);
                        }
                        auto before=stamp();
                        for(int l=0;l<p.trunk;++l)if(layers[l].device==int(d))
                            layer(g,layers[l],x,n,start+offset);
                        if(timed)g.prefill_times.work+=PrefillTimings::ns(before);
                        if(d+1<cards.size()){
                            before=stamp();
                            {
                                std::unique_lock g_lock(lock);
                                cv.wait(g_lock,[&]{return failed||read[d]==i-1;});
                                if(failed)return;
                            }
                            if(timed){g.prefill_times.bubbles_out+=PrefillTimings::ns(before);before=stamp();}
                            g.download(handoff[d].data(),x,size_t(n)*e*sizeof(float));
                            if(timed)g.prefill_times.transfer+=PrefillTimings::ns(before);
                            {
                                std::lock_guard g_lock(lock);
                                sent[d]=i;
                            }
                            cv.notify_all();
                        } else {gather_draft(g,x,offset,n);hidden=x+size_t(n-1)*e;}
                        if(timed)++g.prefill_times.chunks;
                    }
                }catch(...){
                    {std::lock_guard g_lock(lock);failed=true;}
                    cv.notify_all();throw;
                }
            }));
        }catch(...){
            {std::lock_guard g_lock(lock);failed=true;}
            cv.notify_all();throw;
        }
        for(auto& f:workers) f.get();
    }

    int prefill_span() const {
        return o.pipeline&&(!o.drafting||o.mtp_prefill)&&cards.size()>1 ? o.chunk*pipeline_depth : o.chunk;
    }
    void forward(const int* tokens,int count,int start,const float* em,int prompt_end) {
        if(start<0||count<=0||count>prefill_span()||start>o.context-count)
            throw std::runtime_error("Step-5 forward exceeds context/chunk");
        const int e=p.embd;
        pending.clear();first=start;batch=count;
        prompt_batch=prompt_end>0;
        prefill_end=prompt_end;
        mtp_warm_from=prompt_batch&&o.mtp_prefill?std::max(0,prompt_end-p.window):0;
        for(auto& g:cards){g->routes.clear();g->resident_routes.clear();}
        std::vector<float> embeddings(size_t(count)*e);
        const auto& t=p.get("token_embd.weight");
        for(int i=0;i<count;++i){
            if(tokens[i]<0 && em) std::copy_n(em+size_t(i)*e,e,embeddings.data()+size_t(i)*e);
            else {
                if(tokens[i]<0||tokens[i]>=p.vocab)throw std::runtime_error("token ID outside vocabulary");
                decode_row(t,tokens[i],embeddings.data()+size_t(i)*e);
            }
        }
        if(o.drafting) {
            hhost.resize(size_t(count)*e);
            if(em)media=embeddings;
            else media.clear();
        }
        if(count>o.chunk){
            if(o.drafting&&prompt_batch)++mtp_prefill_pipeline;
            pipeline(embeddings.data(),count,start);
            // Retain the final logit row and the committed target hidden rows for MTP.
            for(auto& g:cards)pending.insert(pending.end(),g->routes.begin(),g->routes.end());
            return;
        }
        auto& a=*cards.front();a.set();
        float* x=a.get("state",size_t(count)*e);
        a.upload(x,embeddings.data(),embeddings.size()*sizeof(float));a.sync();
        int last=0;
        for(int i=0;i<p.trunk;++i){
            auto& l=layers[i];auto& g=*cards[l.device];g.set();
            if(l.device!=last) {
                auto* dst=g.get("state",size_t(count)*e);
                g.from(*cards[last],dst,x,size_t(count)*e);x=dst;last=l.device;
            }
            layer(g,l,x,count,start);
        }
        hidden=x;
        if(o.drafting)gather_draft(*cards[headdev],x,0,count);
        for(auto& g:cards)pending.insert(pending.end(),g->routes.begin(),g->routes.end());
    }

    std::vector<float> logits(Device& g,const float* x,Mat w,const float* wn) {
        g.set();
        auto* nx=g.get("out.norm",p.embd);auto* ny=g.get("out.logits",p.vocab);
        // StepFun/vLLM round the residual before final RMSNorm and feed
        // BF16 to the head; quantized GGUF projections remain native.
        norm(g,x,wn,nx,1,p.embd,o.bf16_boundaries,o.bf16_boundaries);
        g.mm(w,nx,ny,1);
        std::vector<float> logits(p.vocab);g.download(logits.data(),ny,logits.size()*sizeof(float));
        return logits;
    }

    float* mtp_forward(int head,const int* tokens,const float* h,int rows,int pos,bool sync_media=false,bool kv_only=false) {
        auto& l=layers[p.trunk+head];auto& g=*cards[headdev];g.set();
        const int e=p.embd;
        std::vector<float> embeddings(size_t(rows)*e);
        auto* t=l.l->get("nextn.embed_tokens.weight");
        if(!t)t=draft_tokens?draft_tokens:&p.get("token_embd.weight");
        for(int i=0;i<rows;++i){
            if(tokens[i]<0 && sync_media)
                std::copy_n(media.data()+size_t(pos-first+i)*e,e,embeddings.data()+size_t(i)*e);
            else decode_row(*t,tokens[i],embeddings.data()+size_t(i)*e);
        }
        auto* d=g.get("draft.h",size_t(rows)*e);
        auto* a=g.get("draft.embedding",size_t(rows)*e);
        auto* z=g.get("draft.concat",size_t(rows)*2*e);
        auto* x=g.get("draft.state",size_t(rows)*e);
        g.upload(d,h,size_t(rows)*e*sizeof(float));g.upload(a,embeddings.data(),embeddings.size()*sizeof(float));
        norm(g,d,l.fp("nextn.hnorm.weight"),d,rows,e,o.bf16_boundaries,o.bf16_boundaries);
        norm(g,a,l.fp("nextn.enorm.weight"),a,rows,e,o.bf16_boundaries,o.bf16_boundaries);
        if(kv_only)gpu::concat_rows<<<grid(size_t(rows)*2*e),256,0,g.s>>>(a,d,z,rows,e);
        else for(int i=0;i<rows;++i){
            g.device_copy(z+size_t(i)*2*e,a+size_t(i)*e,e*sizeof(float));
            g.device_copy(z+size_t(i)*2*e+e,d+size_t(i)*e,e*sizeof(float));
        }
        g.mm(l.mat("nextn.eh_proj.weight"),z,x,rows);
        if(kv_only)draft_kv(g,l,x,rows,pos);
        else layer(g,l,x,rows,pos);
        g.sync();
        return x;
    }
    void sync_draft(const int* tokens,int count,int start) {
        if(!o.drafting||count<=0)return;
        if(start==0){prev_h.assign(p.embd,0);draft_pos=0;}
        if(start!=draft_pos||count>batch||start!=first)throw std::runtime_error("MTP cache does not match the committed prefix");
        const int e=p.embd;
        const bool prefill_kv=prompt_batch&&o.mtp_prefill;
        // Keep the original microbatch sizes at the window boundary and after pipelining.
        // A short slice could switch quant GEMM to GEMV and change the draft cache numerics.
        for(int offset=0;offset<count;offset+=o.chunk){
            const int n=std::min(o.chunk,count-offset),pos=start+offset;
            const auto* src=hhost.data()+size_t(offset)*e;
            if(pos+n>mtp_warm_from){
                std::vector<float> h(size_t(n)*e);
                std::copy(prev_h.begin(),prev_h.end(),h.begin());
                if(n>1)std::copy_n(src,size_t(n-1)*e,h.data()+e);
                // Preserve the existing prefill path. During decode, the output
                // of a dense sliding head is unused when committing tokens.
                const bool commit_kv=!prompt_batch&&o.uses_q8(true)&&!o.graphs&&n<=4;
                for(int head=0;head<p.mtp;++head){
                    const auto& layer=*layers[p.trunk+head].l;
                    const bool decode_kv=commit_kv&&layer.sliding&&!layer.moe;
                    mtp_forward(head,tokens+offset,h.data(),n,pos,true,
                                (prefill_kv&&!(o.graphs&&n<=4))||decode_kv);
                    if(decode_kv)mtp_decode_kv_head_rows+=n;
                }
                if(prompt_batch)mtp_prefill_rows+=n;
            }
            prev_h.assign(src+size_t(n-1)*e,src+size_t(n)*e);
        }
        draft_pos=start+count;
    }
    std::vector<int> draft(int token,int pos,int count) {
        if(!o.drafting||prev_h.empty()||count<=0)return {};
        if(draft_pos!=pos)throw std::runtime_error("MTP seed is outside its committed prefix");
        count=std::min({count,p.mtp,o.context-pos});
        std::vector<float> h=prev_h;
        std::vector<int> ids={token},out;
        auto& g=*cards[headdev];
        for(int head=0;head<count;++head){
            const auto& l=layers[p.trunk+head];
            auto* x=mtp_forward(head,ids.data(),h.data(),int(ids.size()),pos);
            auto* tail=x+size_t(head)*p.embd;
            Mat w=l.mat("nextn.shared_head_head.weight");if(!w)w=dlm?dlm:lm;
            const float* wn=l.fp("nextn.shared_head_norm.weight");
            if(!wn)wn=draft_norm.v?draft_norm.ptr<float>():output_norm.ptr<float>();
            const auto y=logits(g,tail,w,wn);
            const int next=argmax(y);out.push_back(next);
            if(next==p.eos)break;
            ids.push_back(next);
            h.resize(h.size()+p.embd);
            g.download(h.data()+size_t(head+1)*p.embd,tail,p.embd*sizeof(float));
        }
        return out;
    }

    Counters counters() const {
        Counters result;
        for(auto& g:cards){
            result.cpu+=g->stats.cpu;result.gpu+=g->stats.gpu;
            result.fused_batches+=g->stats.fused_batches;
            result.indexed_calls+=g->stats.indexed_calls;
            result.csa_select_calls+=g->stats.csa_select_calls;
            result.csa_packed_calls+=g->stats.csa_packed_calls;
            result.dense_attention_calls+=g->stats.dense_attention_calls;
            result.graph_replays+=g->stats.graph_replays;
            result.gpu_routed+=g->stats.gpu_routed;
            result.miss_cpu_batches+=g->stats.miss_cpu_batches;
            result.miss_gpu_batches+=g->stats.miss_gpu_batches;
            result.miss_gpu_rows+=g->stats.miss_gpu_rows;
            result.miss_bytes+=g->stats.miss_bytes;
            result.stage_cache_hits+=g->stats.stage_cache_hits;
            result.stage_cache_fills+=g->stats.stage_cache_fills;
            result.stage_cache_saved+=g->stats.stage_cache_saved;
            result.prefill_expert_reads+=g->stats.prefill_expert_reads;
            result.prefill_expert_repeats+=g->stats.prefill_expert_repeats;
            result.prefill_expert_repeat_bytes+=g->stats.prefill_expert_repeat_bytes;
            result.prefill_cache_hits+=g->stats.prefill_cache_hits;
            result.prefill_cache_fills+=g->stats.prefill_cache_fills;
            result.prefill_cache_saved+=g->stats.prefill_cache_saved;
            result.prefill_overlap_batches+=g->stats.prefill_overlap_batches;
            result.prefill_overlap_uploads+=g->stats.prefill_overlap_uploads;
        }
        result.bytes=writes;result.swaps=swaps;
        result.mtp_prefill_rows=mtp_prefill_rows;result.mtp_prefill_pipeline=mtp_prefill_pipeline;
        result.mtp_decode_kv_head_rows=mtp_decode_kv_head_rows;
        return result;
    }
    void memory_report() const {
        uint64_t stage_cache_bytes=0,prefill_cache_bytes=0,index_pending_bytes=0,index_summary_bytes=0;
        int stage_cache_gpus=0,prefill_cache_gpus=0,prefill_overlap_gpus=0;
        uint64_t prefill_overlap_bytes=0;
        for(size_t d=0;d<cards.size();++d){
            auto& g=*cards[d];g.set();
            size_t free,total;CUDA(cudaMemGetInfo(&free,&total));
            char pci[32]{};CUDA(cudaDeviceGetPCIBusId(pci,sizeof(pci),g.id));
            uint64_t weights=0,kv=0,drafter=0,pool=0;
            int first=-1,last=-1,slots=0,missing=0;
            for(const auto& l:layers)if(l.device==int(d)){
                const auto k=l.k.size+l.v.size+l.kz.size+l.summary.size;
                index_pending_bytes+=l.kz.size;index_summary_bytes+=l.summary.size;
                if(l.id>=p.trunk){drafter+=l.dense.size+k;continue;}
                if(first<0)first=l.id;
                last=l.id;weights+=l.dense.size;pool+=l.pool.size;kv+=k;
                slots+=int(l.resident.size());missing+=int(l.by_expert.size()-l.resident.size());
            }
            if(d==size_t(headdev)){weights+=out.size+output_norm.size;drafter+=draft_head.size+draft_norm.size;}
            std::cout<<"VRAM dev="<<g.id<<" pci="<<pci<<" total="<<total<<" free="<<free
                <<" layers="<<first<<'-'<<last<<" weights="<<weights<<" kv="<<kv<<" pool="<<pool<<" slots="<<slots
                <<" experts_cpu="<<missing<<" drafter="<<drafter<<'\n';
            if(g.stage_cache_index.slots()){
                std::cout<<"STAGE_CACHE "<<g.id<<' '<<g.stage_cache.size<<' '<<g.stage_cache_index.slots()<<'\n';
                stage_cache_bytes+=g.stage_cache.size;++stage_cache_gpus;
            }
            if(g.prefill_index.slots()){
                std::cout<<"PREFILL_STAGE_CACHE "<<g.id<<' '<<g.prefill_cache.size<<' '<<g.prefill_index.slots()<<'\n';
                prefill_cache_bytes+=g.prefill_cache.size;++prefill_cache_gpus;
            }
            if(g.miss_copy){
                prefill_overlap_bytes+=g.misses[1].weights.size;++prefill_overlap_gpus;
            }
        }
        std::cout<<"INFO csa_index_pending_bytes="<<index_pending_bytes
                 <<" csa_index_summary_bytes="<<index_summary_bytes<<'\n';
        std::cout<<"INFO expert_stage_cache_bytes="<<stage_cache_bytes<<" expert_stage_cache_gpus="<<stage_cache_gpus<<'\n';
        std::cout<<"INFO prefill_expert_cache_bytes="<<prefill_cache_bytes<<" prefill_expert_cache_gpus="<<prefill_cache_gpus<<'\n';
        std::cout<<"INFO prefill_expert_overlap_bytes="<<prefill_overlap_bytes<<" prefill_expert_overlap_gpus="<<prefill_overlap_gpus<<'\n';
    }

    void begin_prefill(const PrefillOptions& opts) {
        prefill_cache_active=opts.cache&&o.prefill_cache_mib>0;
        trace_prefill_experts=opts.trace;
        prefill_overlap_active=opts.overlap;
        profile_prefill=opts.timing;
        profile_csa=opts.csa_timing;
        block_topk=opts.block_topk;
        verify_topk=opts.verify_topk&&block_topk;
        packed_queries=opts.packed_queries;
        hash_regions=opts.region_digest;
        reserve_csa_workspace=opts.reserve_workspace;
        report_csa_workspace=opts.workspace_stats;
        pipeline_depth=opts.depth;
        profile_experts=opts.expert_sample;
        for(auto& g:cards){
            if(prefill_cache_active||opts.trace)g->prefill_index.clear(prefill_cache_active&&opts.repeat);
            g->prefill_times={};
            if(opts.reset_workspace)g->reset_csa_workspace();
            g->expert_times.reset();
            g->prefill_miss_base=g->stats.miss_bytes;
            g->prefill_cpu_base=g->stats.miss_cpu_batches;
            g->prefill_gpu_base=g->stats.miss_gpu_batches;
            if(verify_topk||hash_regions)g->set();
            if(verify_topk)CUDA(cudaMemsetAsync(g->get<int>("ix.check",1),0,sizeof(int),g->s));
            if(hash_regions)CUDA(cudaMemsetAsync(g->get<unsigned long long>("ix.digest",1),0,
                                               sizeof(unsigned long long),g->s));
        }
    }
    void prefill_timing_report() {
        for(auto& g:cards){
            const auto& t=g->prefill_times;
            if(profile_prefill)std::cout<<"PREFILL_GPU gpu="<<g->id<<" chunks="<<t.chunks
                <<" wait_in_ms="<<t.bubbles_in/1.e6<<" wait_out_ms="<<t.bubbles_out/1.e6
                <<" work_ms="<<t.work/1.e6<<" transfer_ms="<<t.transfer/1.e6
                <<" h2d_bytes="<<g->stats.miss_bytes-g->prefill_miss_base
                <<" cpu_batches="<<g->stats.miss_cpu_batches-g->prefill_cpu_base
                <<" gpu_batches="<<g->stats.miss_gpu_batches-g->prefill_gpu_base<<'\n';
            if(profile_experts){
                const auto& e=g->expert_times;
                std::cout<<"PREFILL_EXPERT_TIMING gpu="<<g->id<<" samples="<<e.samples
                    <<" h2d_bytes="<<e.bytes<<" h2d_ms="<<e.ms[ExpertTiming::h2d]
                    <<" resident_ms="<<e.ms[ExpertTiming::resident]<<" shared_ms="<<e.ms[ExpertTiming::shared]
                    <<" streamed_ms="<<e.ms[ExpertTiming::streamed]
                    <<" pinned_ms="<<e.pinned_ns/1.e6<<" pinned_wait_ms="<<e.pinned_wait_ns/1.e6
                    <<" route_ms="<<e.route_ns/1.e6<<" cpu_tail_ms="<<e.cpu_tail_ns/1.e6<<'\n';
            }
            if(profile_csa)std::cout<<"PREFILL_CSA gpu="<<g->id<<" batches="<<t.csa_groups
                <<" score_ms="<<t.score_ms<<" topk_ms="<<t.select_ms<<" attention_ms="<<t.attention_ms<<'\n';
            if(report_csa_workspace)std::cout<<"PREFILL_CSA_WORKSPACE gpu="<<g->id
                <<" score_grows="<<t.score_grows<<" dot_grows="<<t.dot_grows
                <<" score_bytes="<<g->csa_scores.size<<" dot_bytes="<<g->csa_dots.size<<'\n';
            if(hash_regions&&t.digest_groups){
                unsigned long long digest=0;g->set();
                g->download(&digest,g->get<unsigned long long>("ix.digest",1),sizeof(digest));
                std::cout<<"PREFILL_CSA_DIGEST gpu="<<g->id<<" groups="<<t.digest_groups
                    <<" digest="<<digest<<'\n';
            }
            if(verify_topk&&t.topk_checks){
                int errors=0;g->set();g->download(&errors,g->get<int>("ix.check",1),sizeof(int));
                std::cout<<"PREFILL_CSA_CHECK gpu="<<g->id<<" batches="<<t.topk_checks<<" errors="<<errors<<'\n';
            }
        }
    }
    void prefill_expert_report() const {
        for(const auto& g:cards)if(g->prefill_index.slots()){
            std::cout<<"PREFILL_QUOTA gpu="<<g->id<<" rebalances="<<g->prefill_index.rebalances()<<" layers=";
            bool first=true;
            for(int l=0;l<int(g->prefill_index.layer_count());++l)if(g->prefill_index.holds_layer(l)){
                std::cout<<(first?"":",")<<l<<':'<<g->prefill_index.quota(l);first=false;
            }
            std::cout<<'\n';
        }
        for(const auto& g:cards)for(int l=0;l<int(g->prefill_index.layer_count());++l){
            const auto& repeats=g->prefill_index.repeats(l);
            std::vector<int> top;
            for(int id=0;id<int(repeats.size());++id)if(repeats[id])top.push_back(id);
            if(top.empty())continue;
            const size_t n=std::min<size_t>(top.size(),8);
            std::partial_sort(top.begin(),top.begin()+n,top.end(),[&](int a,int b){
                return repeats[a]==repeats[b]?a<b:repeats[a]>repeats[b];
            });
            std::cout<<"PREFILL_EXPERTS gpu="<<g->id<<" layer="<<l<<" adjacent="<<
                std::accumulate(repeats.begin(),repeats.end(),uint64_t(0))<<" top=";
            for(size_t i=0;i<n;++i)std::cout<<(i?",":"")<<top[i]<<':'<<repeats[top[i]];
            std::cout<<'\n';
        }
    }

    void begin_stage_cache(bool enabled) {
        stage_cache_active=enabled&&o.drafting;
        // The benchmark starts cold for each request. Completed GPU work is
        // ordered on the same stream even if a slot is reused in the next turn.
        if(stage_cache_active)for(auto& g:cards)g->stage_cache_index.clear();
    }

    void commit(int through) {
        // Statistics include only committed positions. Rejected verification rows are discarded.
        if(first==0)last_commit=0;
        if(through<first||through>first+batch)throw std::runtime_error("invalid Step-5 commit position");
        for(auto& g:cards)if(!g->resident_routes.empty()){
            g->set();g->resident_readback.resize(g->resident_routes.size()*32);
            g->download(g->resident_readback.data(),g->get<int>("route.history",size_t(p.trunk)*32),
                        g->resident_readback.size()*sizeof(int));
            for(size_t l=0;l<g->resident_routes.size();++l)
                for(int pos=std::max(first,last_commit);pos<through;++pos)
                    for(int i=0;i<8;++i)
                        pending.push_back({pos,g->resident_routes[l],g->resident_readback[l*32+(pos-first)*8+i]});
            g->resident_routes.clear();
        }
        for(const auto& w:pending)if(w.pos>=last_commit&&w.pos<through){
            auto& l=layers[w.layer];auto& v=l.visits[w.expert];
            if(v<UINT64_MAX)++v;
            l.recent[w.expert]+=1;
        }
        pending.clear();last_commit=through;
        if(!o.learn||batch>4||++decodes%32)return;
        int swaps=0;
        for(auto& l:layers)if(l.l->moe){
            for(auto& v:l.recent)v*=.8f;
            if(l.resident.empty()||swaps>=16)continue;
            int hot=-1,cold=-1;
            for(int id=0;id<p.experts;++id){
                if(l.by_expert[id]<0 && (hot<0||l.recent[id]>l.recent[hot]))hot=id;
                if(l.by_expert[id]>=0 && (cold<0||l.recent[id]<l.recent[cold]))cold=id;
            }
            if(hot>=0&&cold>=0&&l.recent[hot]>l.recent[cold]+1.6f){
                auto& g=*cards[l.device];g.set();l.load_expert(g,hot,l.by_expert[cold]);g.sync();
                ++this->swaps;writes+=l.expert_bytes;++swaps;
            }
        }
    }
};

Model::Model(const Pack& p,const Options& o):p(std::make_unique<Impl>(p,o)){}
Model::~Model()=default;
void Model::forward(const int* t,int n,int s,const float* em,int end){p->forward(t,n,s,em,end);}
std::vector<float> Model::logits(int r){
    if(r<0)r=p->batch-1;
    if(r<0||r>=p->batch)throw std::runtime_error("bad Step-5 logits row");
    if(p->batch>p->o.chunk&&r!=p->batch-1)throw std::runtime_error("Step-5 prefill retains the last logits only");
    size_t off=p->batch>p->o.chunk?0:size_t(r)*p->p.embd;
    return p->logits(*p->cards[p->headdev],p->hidden+off,p->lm,p->output_norm.ptr<float>());
}
void Model::draft_sync(const int* t,int n,int s) {p->sync_draft(t,n,s);}
std::vector<int> Model::draft(int t,int pos,int n){return p->draft(t,pos,n);}
void Model::commit_routes(int pos){p->commit(pos);}
void Model::save_profile()const{p->save();}
Counters Model::counters()const{return p->counters();}
int Model::prefill_span()const{return p->prefill_span();}
void Model::request_paths(bool grouped,bool pipeline,bool drafting,bool learn,bool fused,bool indexed,bool graphs,bool gpu_router,MissMode misses,bool mtp_prefill) {
    p->o.mtp_prefill=mtp_prefill;
    p->o.gpu_router=gpu_router;p->o.misses=misses;
    p->o.grouped=grouped;p->o.pipeline=pipeline;p->o.drafting=drafting;p->o.learn=learn;
    p->o.fused_csa=fused;p->o.indexed=indexed;p->o.graphs=graphs;
}
int Model::cuda_device()const{return p->cards[p->headdev]->id;}
void Model::memory_report()const{p->memory_report();}
void Model::begin_stage_cache(bool enabled){p->begin_stage_cache(enabled);}
void Model::begin_prefill(const PrefillOptions& opts){p->begin_prefill(opts);}
void Model::prefill_timing_report(){p->prefill_timing_report();}
void Model::prefill_expert_report()const{p->prefill_expert_report();}
} // namespace step5
