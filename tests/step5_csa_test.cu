#include "step5_fast.cuh"
#include "step5_route.cuh"
#include <algorithm>
#include <cmath>
#include <cstring>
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
static void block_topk() {
    std::mt19937 rand(71);
    for(int first:{8192,9001,16377,16384,16385,27413,32761}){
        constexpr int queries=8;
        const int nr=(first+queries-1)/region;
        std::vector<float> scores(size_t(queries)*providers*nr);
        for(int g=0;g<queries*providers;++g)for(int r=0;r<nr;++r){
            float score=g%4==0?0.f:g%4==1?float(int(rand()%150)-75):
                        g%4==2?float(rand()%1700)*.001f-.5f:
                        r%3==0?-INFINITY:float(r%200)*.1f;
            scores[size_t(g)*nr+r]=score;
        }
        Device<float> a(scores.size());a.put(scores);
        std::vector<int> old(queries*providers*selected),next(old.size());
        Device<int> b(old.size());
        select_regions<<<queries*providers,256>>>(a.p,b.p,nr,first,queries);
        b.get(old);
        if(nr<=2048)select_regions_block<8><<<queries*providers,256>>>(a.p,b.p,nr,first);
        else select_regions_block<16><<<queries*providers,256>>>(a.p,b.p,nr,first);
        b.get(next);
        if(old!=next)throw std::runtime_error("block top-k physical rows differ from streaming radix");
    }
}
static void proxy_rounding() {
    const std::vector<float> q{0.f,-0.f,.0009765625f,.0029296875f,-.0029296875f,448.f,464.f,-464.f,
                               464.01f,-500.f,INFINITY,-INFINITY,NAN};
    const std::vector<float> want{0.f,-0.f,0.f,.00390625f,-.00390625f,448.f,448.f,-448.f,
                                  NAN,NAN,INFINITY,-INFINITY,NAN};
    Device<float> in(q.size());in.put(q);
    Device<__half> out(q.size());
    query_proxy<<<1,32>>>(in.p,out.p,q.size());
    std::vector<__half> actual(q.size());out.get(actual);
    for(size_t i=0;i<q.size();++i){
        const float got=__half2float(actual[i]);
        if(std::isnan(want[i])?!std::isnan(got):(got!=want[i]||std::signbit(got)!=std::signbit(want[i])))
            throw std::runtime_error("CSA E4M3FN rounding / overflow mismatch");
    }
}
static float cpu_bf16(float x) { return __bfloat162float(__float2bfloat16(x)); }
static void norm_rope() {
    constexpr float eps=1.e-5f, theta=1.e7f;
    std::vector<float> bias(ix_dim),weight(ix_dim);
    for(int d=0;d<ix_dim;++d){
        bias[d]=float(d%11-5)/64.f;
        weight[d]=float(d%13-6)/32.f;
    }
    Device<float> b(ix_dim),w(ix_dim);b.put(bias);w.put(weight);
    for(bool layer_norm:{false,true}){
        const int heads=layer_norm?1:ix_heads, rows=2*heads;
        std::vector<float> input(rows*ix_dim),out(input.size());
        for(int i=0;i<rows*ix_dim;++i)input[i]=float((i*37+i/ix_dim*11)%197-90)/113.f;
        Device<float> buf(input.size());
        for(int start:{0,4096,143999,1048574}){
            buf.put(input);
            index_norm_rope<<<rows,ix_dim>>>(buf.p,w.p,layer_norm?b.p:nullptr,start,heads,eps,theta,layer_norm);
            buf.get(out);
            for(int r=0;r<rows;++r){
                float x[ix_dim],s[ix_dim],ss[ix_dim],normalized[ix_dim];
                for(int d=0;d<ix_dim;++d){
                    x[d]=cpu_bf16(input[r*ix_dim+d]);s[d]=x[d];ss[d]=x[d]*x[d];
                }
                for(int h=ix_dim/2;h;h/=2)for(int d=0;d<h;++d){s[d]+=s[d+h];ss[d]+=ss[d+h];}
                const float mean=layer_norm?s[0]/ix_dim:0.f;
                const float inv=1.f/std::sqrt(ss[0]/ix_dim-mean*mean+eps);
                for(int d=0;d<ix_dim;++d)
                    normalized[d]=cpu_bf16((x[d]-mean)*inv*(cpu_bf16(weight[d])+(layer_norm?0.f:1.f))+
                                          (layer_norm?cpu_bf16(bias[d]):0.f));
                for(int d=0;d<ix_dim;++d){
                    float expected=normalized[d];
                    if(d<32){
                        int j=d%16;
                        const float angle=(start+r/heads)*(1.f/std::pow(theta,float(j)/16));
                        const float c=cpu_bf16(std::cos(angle)),sn=cpu_bf16(std::sin(angle));
                        expected=cpu_bf16(d<16?normalized[j]*c-normalized[j+16]*sn:
                                                normalized[j]*sn+normalized[j+16]*c);
                    }
                    const float got=out[r*ix_dim+d];
                    if(!std::isfinite(got)||std::abs(got-expected)>.008f*std::max(1.f,std::abs(expected)))
                        throw std::runtime_error("CSA BF16 index normalization / long-position RoPE mismatch");
                }
            }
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
    store_index<<<8,256>>>(dk.p,dz.p,kz.p,0,8);
    summarize<<<1,256>>>(kz.p,s.p,0,8);
    std::vector<__half> sums(256);
    s.get(sums);
    double total=0,value=0;
    for(int r=0;r<8;++r){const double w=std::exp(double(z[r*256])-4);total+=w;value+=w*k[r*256];}
    for(auto x:sums)if(std::abs(__half2float(x)-value/total)>.032)throw std::runtime_error("CSA summary mismatch");
    std::fill(z.begin(),z.end(),0.f);
    z[0]=200.f;
    dz.put(z);
    store_index<<<8,256>>>(dk.p,dz.p,kz.p,0,8);
    summarize<<<1,256>>>(kz.p,s.p,0,8);
    s.get(sums);
    for(int d=0;d<256;++d)
        if(__half2float(sums[d])!=(d==0?k[0]:0.f))throw std::runtime_error("CSA summary denominator floor mismatch");
}
static void pending_ring() {
    constexpr int context=96,chunk=23,capacity=step5::csa_index_rows(context,chunk);
    static_assert(capacity == 32 && capacity < context);
    Device<float> dk(chunk*ix_dim),dz(chunk*ix_dim);
    Device<__nv_bfloat16> full(context*2*ix_dim),ring(capacity*2*ix_dim);
    Device<__half> a(context/region*ix_dim),b(context/region*ix_dim);
    std::vector<__half> expected(context/region*ix_dim),got(expected.size());
    // Repeat positions following a partial speculative rejection. First verify
    // crosses a completed region, the second crosses the physical ring end.
    const int starts[]={0,23,30,31,35,58,62,63,67};
    const int counts[]={23,7,4,4,23,4,4,4,23};
    for(int t=0;t<9;++t){
        int pos=starts[t],rows=counts[t];
        std::vector<float> k(rows*ix_dim),z(k.size());
        for(size_t j=0;j<k.size();++j){
            k[j]=float(int((j*13+t*19)%53)-26)/8;
            z[j]=float(int((j*7+t*23)%37)-18)/16;
        }
        dk.put(k);dz.put(z);
        store_index<<<rows,ix_dim>>>(dk.p,dz.p,full.p,pos,context);
        store_index<<<rows,ix_dim>>>(dk.p,dz.p,ring.p,pos,capacity);
        const int from=pos/region,to=(pos+rows)/region;
        if(from==to)continue;
        summarize<<<to-from,ix_dim>>>(full.p,a.p,from,context);
        summarize<<<to-from,ix_dim>>>(ring.p,b.p,from,capacity);
        a.get(expected);b.get(got);
        for(int j=0;j<to*ix_dim;++j)if(__half2float(expected[j])!=__half2float(got[j]))
            throw std::runtime_error("CSA pending ring differs after wrap/rejected draft");
    }
    std::cout<<"CSA pending ring: exact full-cache summaries after wraps and rejected drafts\n";
}
static void score_paths() {
    constexpr int n=7,nr=522,first=4149;
    std::mt19937 rand(12);
    std::vector<__half> q(n*ix_heads*ix_dim),s(nr*ix_dim);
    std::vector<float> w(n*ix_heads),dots(n*ix_heads*nr),expected(n*providers*nr,-INFINITY);
    auto quant=[&]{return float(int(rand()%17)-8)*.0625f;};
    for(auto& x:q)x=__float2half(quant());
    for(auto& x:s)x=__float2half(quant());
    for(auto& x:w)x=quant();
    constexpr int invalid_region=2;
    s[invalid_region*ix_dim]=__float2half(NAN);
    for(int i=0;i<n;++i)for(int g=0;g<providers;++g)for(int r=0;r<nr;++r){
        float score=0.f;
        for(int h=0;h<4;++h){
            const int j=i*ix_heads+g*4+h;
            float dot=0.f;
            for(int d=0;d<ix_dim;++d)dot+=__half2float(q[j*ix_dim+d])*__half2float(s[r*ix_dim+d]);
            dots[j*nr+r]=dot;
            // Keep the oracle literal, independent of the CUDA scale constant.
            score+=std::max(0.f,dot)*w[j]*.5f;
        }
        if(r<(first+i)/region&&r!=invalid_region)expected[(i*providers+g)*nr+r]=score;
    }
    Device<__half> dq(q.size()),ds(s.size());
    Device<float> dw(w.size()),dd(dots.size()),out(expected.size());
    Device<int> ids(n*providers*selected);
    dq.put(q);ds.put(s);dw.put(w);dd.put(dots);
    for(bool fused:{false,true}){
        if(fused)fused_scores<<<dim3((nr+15)/16,(n+3)/4),128>>>(dq.p,dw.p,ds.p,out.p,nr,n,first);
        else reduce_scores<<<(expected.size()+255)/256,256>>>(dd.p,dw.p,ds.p,out.p,nr,n,first);
        std::vector<float> actual(expected.size());out.get(actual);
        for(size_t i=0;i<actual.size();++i){
            const bool wrong=std::isfinite(expected[i])?!
                (std::abs(actual[i]-expected[i])<=1.e-6f):actual[i]!=-INFINITY;
            if(wrong)throw std::runtime_error("CSA provider score or mask mismatch");
        }
        select_regions<<<n*providers,256>>>(out.p,ids.p,nr,first,n);
        std::vector<int> chosen(n*providers*selected);ids.get(chosen);
        for(int i=0;i<n;++i)for(int g=0;g<providers;++g){
            const int pos=first+i,group=i*providers+g;
            std::vector<int> order(pos/region);
            std::iota(order.begin(),order.end(),0);
            std::stable_sort(order.begin(),order.end(),[&](int a,int b){return expected[group*nr+a]>expected[group*nr+b];});
            order.resize(budget);
            std::sort(order.begin(),order.end());order.push_back(pos/region);
            int k=0;
            for(int r:order)for(int j=0;j<region&&r*region+j<=pos;++j)
                if(chosen[group*selected+k++]!=r*region+j)throw std::runtime_error("CSA score selection mismatch");
            while(k<selected)if(chosen[group*selected+k++]!=-1)throw std::runtime_error("CSA selected future token");
        }
    }
}
static void long_merge() {
    constexpr int D=192,H=3;
    for(int tiles:{33,34,385}){
        std::vector<float> partial(H*tiles*D),stats(H*tiles*2),actual(H*D);
        for(int h=0;h<H;++h)for(int t=0;t<tiles;++t){
            const int i=h*tiles+t;
            const bool valid=h!=2&&t%7!=4;
            stats[2*i]=valid?float((t*3+h)%101-70)*.5f:-INFINITY;
            stats[2*i+1]=valid?float(t%19+1):0.f;
            for(int c=0;c<D;++c)partial[i*D+c]=valid?float((c+t*2)%23-11)*.1f:0.f;
        }
        Device<float> p(partial.size()),s(stats.size()),o(actual.size());
        p.put(partial);s.put(stats);
        attention_merge_long<<<H,D>>>(p.p,s.p,o.p,tiles);
        o.get(actual);
        for(int h=0;h<H;++h)for(int c=0;c<D;++c){
            double y=0,d=0;
            for(int t=0;t<tiles;++t){
                const int i=h*tiles+t;
                const double w=std::exp(double(stats[2*i]));
                d+=w*stats[2*i+1];y+=w*partial[i*D+c];
            }
            if(!std::isfinite(actual[h*D+c])||std::abs(actual[h*D+c]-(d?y/d:0))>1.e-6)
                throw std::runtime_error("long attention softmax merge mismatch");
        }
        if(tiles==attention_merge_short_tiles){
            attention_merge<<<H,D>>>(p.p,s.p,o.p,tiles);
            std::vector<float> previous(actual.size());o.get(previous);
            for(size_t i=0;i<actual.size();++i)
                if(std::abs(previous[i]-actual[i])>1.e-6)
                    throw std::runtime_error("attention merge threshold mismatch");
        }
    }
}
static void indexed(bool q8,float q_scale,int start=4321) {
    constexpr int H=64,K=4,D=192,batch=3;
    const int slots=start+batch+28;
    std::mt19937 rand(17);
    std::normal_distribution<float> dist(0,.35f);
    std::vector<float> q(batch*H*D),k(slots*K*D),v(k.size());
    for(auto* a:{&q,&k,&v})for(float& x:*a)x=dist(rand);
    for(float& x:q)x*=q_scale;
    Device<float> dq(q.size()),dk(k.size()),dv(v.size());
    dq.put(q);dk.put(k);dv.put(v);
    Device<uint8_t> ks(size_t(slots)*K*(q8?204:384)),vs(size_t(slots)*K*(q8?204:384));
    store_kv<<<slots*K,D>>>(dk.p,ks.p,0,slots,K,q8);
    store_kv<<<slots*K,D>>>(dv.p,vs.p,0,slots,K,q8);
    Device<int> di(batch*K*selected);
    std::vector<int> ids(batch*K*selected,-1);
    for(int b=0;b<batch;++b)for(int g=0;g<K;++g){
        // Include full, ragged and empty provider selections in the same launch.
        if(b==0&&g==0)continue;
        int n=0;
        for(int i=0;i<start+b&&n<selected-1;++i)if(g==0||(i/8+g+b)%3!=0)
            ids[(b*K+g)*selected+n++]=i;
        ids[(b*K+g)*selected+n]=start+b;
    }
    di.put(ids);
    const int n_old=(selected+tile-1)/tile,n_new=(selected+indexed_tile-1)/indexed_tile;
    Device<float> work(size_t(batch)*H*n_new*D),stat(size_t(batch)*H*n_new*2),o(q.size());
    attention<<<(batch*H*n_old+3)/4,128>>>(dq.p,ks.p,vs.p,di.p,work.p,stat.p,start,batch,H,K,slots,0,n_old,q8);
    attention_merge<<<batch*H,D>>>(work.p,stat.p,o.p,n_old);
    std::vector<float> reference(q.size()),actual(q.size());
    o.get(reference);
    const dim3 grid(K,n_new,batch);
    if(q8)indexed_attention<true><<<grid,indexed_warps*32>>>(dq.p,ks.p,vs.p,di.p,work.p,stat.p,start,slots,n_new);
    else indexed_attention<false><<<grid,indexed_warps*32>>>(dq.p,ks.p,vs.p,di.p,work.p,stat.p,start,slots,n_new);
    attention_merge<<<batch*H,D>>>(work.p,stat.p,o.p,n_new,indexed_softmax_ftz);
    o.get(actual);
    float maxerr=0;
    for(size_t i=0;i<reference.size();++i){
        if(!std::isfinite(actual[i]))throw std::runtime_error("indexed attention non-finite result");
        if(i<16*D&&actual[i]!=0.f)throw std::runtime_error("empty indexed provider returned data");
        maxerr=std::max(maxerr,std::abs(reference[i]-actual[i]));
    }
    std::cout << (q8?"Q8":"F16") << " indexed CSA vs FP32, Q amplitude " << q_scale << ": max error " << maxerr << '\n';
    if(maxerr>1.e-3f)throw std::runtime_error("indexed attention mismatch");

    std::vector<float> p_before(size_t(batch)*H*n_new*D),s_before(size_t(batch)*H*n_new*2);
    work.get(p_before);stat.get(s_before);
    Device<uint32_t> packed(q.size()/2);
    prepare_indexed_queries<<<(q.size()/2+255)/256,256>>>(dq.p,packed.p,q.size()/2);
    if(q8)indexed_attention<true,indexed_tile,true><<<grid,indexed_warps*32>>>(
        packed.p,ks.p,vs.p,di.p,work.p,stat.p,start,slots,n_new);
    else indexed_attention<false,indexed_tile,true><<<grid,indexed_warps*32>>>(
        packed.p,ks.p,vs.p,di.p,work.p,stat.p,start,slots,n_new);
    attention_merge<<<batch*H,D>>>(work.p,stat.p,o.p,n_new,indexed_softmax_ftz);
    std::vector<float> p_after(p_before.size()),s_after(s_before.size()),out(actual.size());
    work.get(p_after);stat.get(s_after);o.get(out);
    auto bits=[](const auto& a,const auto& b){return std::memcmp(a.data(),b.data(),a.size()*sizeof(float))==0;};
    if(!bits(p_before,p_after)||!bits(s_before,s_after)||!bits(actual,out))
        throw std::runtime_error("packed query changed indexed CSA arithmetic");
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
    try{
        topk();block_topk();proxy_rounding();norm_rope();summaries();pending_ring();score_paths();long_merge();
        for(bool q8:{false,true})for(float q_scale:{1.f,4.f})indexed(q8,q_scale);
        indexed(true,4.f,32771);
        for(int r:{1,2,3,4})for(bool n:{false,true})resident_router(r,n);
        resident_router(4,true,true);
        std::cout<<"Step-5 CSA, dense softmax merge and resident router tests passed\n";
    }
    catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
