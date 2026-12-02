#include "step5_kernels.cuh"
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
int main() {
    try{topk();summaries();std::cout<<"Step-5 CSA: CPU parity for top-k boundaries, ties, four providers and summaries\n";}
    catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
