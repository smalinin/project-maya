#include "step5_fast.cuh"
#include "step5_route.cuh"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

using namespace step5::gpu;

void check(cudaError_t s) {
    if(s!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(s));
}
template<class T> struct Device {
    T* p=nullptr;
    explicit Device(size_t n) { check(cudaMalloc(&p,n*sizeof(T))); }
    ~Device(){ if(p)cudaFree(p); }
    void put(const std::vector<T>& v){check(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));}
    void get(std::vector<T>& v){check(cudaMemcpy(v.data(),p,v.size()*sizeof(T),cudaMemcpyDeviceToHost));}
};
static void topk() {
    std::mt19937 rand(7);
    for(int pos:{0,7,8,4095,4096,4097,4103,4104,59999,143999}){
        int nr=std::max(1,pos/8);
        std::vector<float> score(4*nr);
        for(int i=0;i<4*nr;++i)score[i]=i<nr?0.f:float(int(rand()%150)-75);
        Device<float> a(score.size());a.put(score);
        Device<int> b(4*selected);
        select_regions<<<4,256>>>(a.p,b.p,nr,pos,1);
        std::vector<int> out(4*selected);b.get(out);
        for(int g=0;g<4;++g){
            int n=pos/8;
            std::vector<int> ids(n);
            std::iota(ids.begin(),ids.end(),0);
            std::stable_sort(ids.begin(),ids.end(),[&](int a,int b){return score[g*nr+a]>score[g*nr+b];});
            ids.resize(std::min(n,512));std::sort(ids.begin(),ids.end());ids.push_back(n);
            int k=0;
            for(int r:ids)for(int j=0;j<8&&r*8+j<=pos;++j)
                if(out[g*selected+k++]!=r*8+j)throw std::runtime_error("CSA physical selection mismatch");
            while(k<selected)if(out[g*selected+k++]!=-1)throw std::runtime_error("future row not masked");
        }
    }
}
static void summaries() {
    std::vector<float> k(8*256),z(8*256);
    for(int r=0;r<8;++r)for(int d=0;d<256;++d){k[r*256+d]=float(r-2)/4;z[r*256+d]=r==5?4.f:0;}
    Device<float> dk(k.size()),dz(z.size());
    dk.put(k);dz.put(z);
    Device<__nv_bfloat16> kz(8*512);
    Device<__half> s(256);
    store_index<<<8,256>>>(dk.p,dz.p,kz.p,0);
    summarize<<<1,256>>>(kz.p,s.p,0);
    std::vector<__half> sums(256);
    s.get(sums);
    double total=0,value=0;
    for(int r=0;r<8;++r){const double w=std::exp(double(z[r*256])-4);total+=w;value+=w*k[r*256];}
    for(auto x:sums)if(std::abs(__half2float(x)-value/total)>.032)throw std::runtime_error("CSA summary mismatch");
}
static void fused() {
    constexpr int n=7,nr=519,first=4149;
    std::mt19937 rand(12);
    std::vector<__half> q(n*ix_heads*ix_dim),s(nr*ix_dim);
    std::vector<float> w(n*ix_heads);
    auto quant=[&]{return float(int(rand()%17)-8)*.0625f;};
    for(auto& x:q)x=__float2half(quant());
    for(auto& x:s)x=__float2half(quant());
    for(auto& x:w)x=quant();
    Device<__half> dq(q.size()),ds(s.size());
    Device<float> dw(w.size()),out(n*nr*providers);
    dq.put(q);ds.put(s);dw.put(w);
    fused_scores<<<dim3((nr+15)/16,(n+3)/4),128>>>(dq.p,dw.p,ds.p,out.p,nr,n,first);
    std::vector<float> scores(n*nr*providers);out.get(scores);
    for(int i=0;i<n;++i)for(int g=0;g<providers;++g)for(int r=0;r<nr;++r){
        const float got=scores[(i*providers+g)*nr+r];
        if(r>=(first+i)/region){
            if(got!=-INFINITY)throw std::runtime_error("fused scores did not mask future region");
            continue;
        }
        float sum=0;
        for(int h=0;h<4;++h){
            const int j=i*ix_heads+g*4+h;
            float dot=0;
            for(int d=0;d<ix_dim;++d)dot+=__half2float(q[j*ix_dim+d])*__half2float(s[r*ix_dim+d]);
            sum+=std::max(0.f,dot)*w[j];
        }
        if(std::abs(got-sum*.015625f)>1e-6f)
            throw std::runtime_error("fused score mismatch");
    }
}
static void indexed(bool q8,bool sparse) {
    constexpr int H=64,K=4,D=192,batch=3;
    const int slots=sparse?4352:519, start=sparse?4321:526, window=sparse?0:512;
    const int extent=sparse?selected:window;
    std::mt19937 rand(17);
    std::normal_distribution<float> dist(0,.35f);
    std::vector<float> q(batch*H*D),k(slots*K*D),v(k.size());
    for(auto* a:{&q,&k,&v})for(float& x:*a)x=dist(rand);
    Device<float> dq(q.size()),dk(k.size()),dv(v.size());
    dq.put(q);dk.put(k);dv.put(v);
    Device<uint8_t> ks(size_t(slots)*K*(q8?204:384)),vs(size_t(slots)*K*(q8?204:384));
    store_kv<<<slots*K,D>>>(dk.p,ks.p,0,slots,K,q8);
    store_kv<<<slots*K,D>>>(dv.p,vs.p,0,slots,K,q8);
    Device<int> di(batch*K*selected);
    if(sparse){
        std::vector<int> ids(batch*K*selected,-1);
        for(int b=0;b<batch;++b)for(int g=0;g<K;++g){
            int n=0;
            for(int i=0;i<start+b;++i)if((i/8+g+b)%3!=0)
                ids[(b*K+g)*selected+n++]=i;
            ids[(b*K+g)*selected+n]=start+b;
        }
        di.put(ids);
    }
    const int* ids=sparse?di.p:nullptr;
    const int n_old=(extent+tile-1)/tile,n_new=(extent+indexed_tile-1)/indexed_tile;
    Device<float> work(size_t(batch)*H*n_new*D),stat(size_t(batch)*H*n_new*2),o(q.size());
    const int blocks=batch*H*n_old;
    attention<<<(blocks+3)/4,128>>>(dq.p,ks.p,vs.p,ids,work.p,stat.p,start,batch,H,K,slots,window,n_old,q8);
    attention_merge<<<batch*H,D>>>(work.p,stat.p,o.p,n_old);
    std::vector<float> reference(q.size()),actual(q.size());
    o.get(reference);
    const dim3 grid(K,n_new,batch);
    if(q8)indexed_attention<true><<<grid,128>>>(dq.p,ks.p,vs.p,ids,work.p,stat.p,start,H,K,slots,window,n_new);
    else indexed_attention<false><<<grid,128>>>(dq.p,ks.p,vs.p,ids,work.p,stat.p,start,H,K,slots,window,n_new);
    attention_merge<<<batch*H,D>>>(work.p,stat.p,o.p,n_new);
    o.get(actual);
    float maxerr=0;
    for(size_t i=0;i<reference.size();++i){
        if(!std::isfinite(actual[i]))throw std::runtime_error("indexed attention non-finite result");
        maxerr=std::max(maxerr,std::abs(reference[i]-actual[i]));
    }
    std::cout << (q8?"Q8":"F16") << (sparse?" indexed CSA":" SWA ring") << " max error " << maxerr << '\n';
    if(maxerr>1.e-4f)throw std::runtime_error("indexed attention mismatch");
}
static void resident_router(int rows,bool normalize,bool masked=false) {
    constexpr int E=352,used=8,stride=256;
    const int n=rows*used;
    std::vector<float> logits(rows*E),bias(E),weights(n);
    std::vector<int> slots(E),picks(n),bounds(n+1),order(n),map(n),n_groups(1);
    std::vector<unsigned long long> addresses(n);
    std::iota(slots.begin(),slots.end(),0);
    std::reverse(slots.begin(),slots.end());  // slots intentionally do not follow expert ID
    for(int row=0;row<rows;++row)for(int e=0;e<E;++e)
        logits[row*E+e]=row==0?0.f:float((e+row*2)%37-18)/4.f;
    for(int e=0;e<E;++e)bias[e]=masked?-INFINITY:float((e%5)-2)/8.f;
    Device<float> l(logits.size()),b(E),pweight(n),out_weight(n);
    Device<int> s(E),p(n),g(1),bo(n+1),o(n),m(n);
    Device<uint8_t> pool(E*stride);
    Device<unsigned long long> ptr(n);
    l.put(logits);b.put(bias);s.put(slots);
    select_experts<<<rows,256>>>(l.p,b.p,E,1.5f,normalize,p.p,pweight.p);
    group_resident<<<1,32>>>(p.p,pweight.p,s.p,pool.p,stride,n,ptr.p,bo.p,o.p,g.p,m.p,out_weight.p);
    p.get(picks);out_weight.get(weights);ptr.get(addresses);g.get(n_groups);
    bo.get(bounds);o.get(order);m.get(map);
    std::vector<std::vector<int>> by_slot(E);
    for(int row=0;row<rows;++row){
        auto prob=[&](int i){return 1.f/(1.f+std::exp(-logits[row*E+i]));};
        std::vector<int> ids(E);
        std::iota(ids.begin(),ids.end(),0);
        std::partial_sort(ids.begin(),ids.begin()+used,ids.end(),[&](int a,int b0){
            const auto aa=prob(a)+bias[a],bb=prob(b0)+bias[b0];
            return aa==bb?a<b0:aa>bb;
        });
        ids.resize(used);
        float sum=0;
        for(int j=0;j<used;++j){
            if(ids[j]!=picks[row*used+j])throw std::runtime_error("GPU router picked different expert");
            sum+=prob(ids[j]);
        }
        std::sort(ids.begin(),ids.end(),[&](int a,int b0){return slots[a]<slots[b0];});
        for(int j=0;j<used;++j){
            const int entry=row*used+j;
            const float expected=1.5f*prob(ids[j])/(normalize?sum:1.f);
            if(std::abs(weights[entry]-expected)>1e-6f||map[entry]!=entry)
                throw std::runtime_error("GPU router weights or order mismatch");
            by_slot[slots[ids[j]]].push_back(entry);
        }
    }
    int group=0,entry=0;
    for(int slot=0;slot<E;++slot){
        if(by_slot[slot].empty())continue;
        if(addresses[group]!=reinterpret_cast<unsigned long long>(pool.p+slot*stride)||bounds[group]!=entry)
            throw std::runtime_error("GPU router group mismatch");
        for(int e:by_slot[slot])
            if(order[entry++]!=e)throw std::runtime_error("GPU router grouped lanes mismatch");
        ++group;
    }
    if(n_groups[0]!=group||bounds[group]!=n)throw std::runtime_error("GPU router totals mismatch");
}
int main() {
    try{topk();summaries();fused();for(bool q8:{false,true})for(bool sparse:{false,true})indexed(q8,sparse);for(int r:{1,2,3,4})for(bool n:{false,true})resident_router(r,n);resident_router(4,true,true);std::cout<<"Step-5 CSA and resident router: CPU parity for top-k boundaries, ties, four providers and summaries\n";}
    catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
