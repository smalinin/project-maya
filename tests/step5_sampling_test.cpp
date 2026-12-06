#include "step5_sampling.hpp"
#include <cstdint>
#include <iostream>
#include <numeric>

static int reference(std::vector<float> logits,double temp,int k,double p,double min_p,std::mt19937_64& rng){
    for(float& x:logits)if(!std::isfinite(x))x=-INFINITY;
    const float top=*std::max_element(logits.begin(),logits.end());
    if(temp==0)return int(std::max_element(logits.begin(),logits.end())-logits.begin());
    std::vector<int> order(logits.size());
    std::iota(order.begin(),order.end(),0);
    if(!k||k>int(order.size()))k=int(order.size());
    std::partial_sort(order.begin(),order.begin()+k,order.end(),[&](int a,int b){
        return logits[a]==logits[b]?a<b:logits[a]>logits[b];
    });
    std::vector<double> w;
    double sum=0;
    for(int i=0;i<k;++i){
        double x=std::exp((logits[order[i]]-top)/temp);
        if(x<min_p)break;
        sum+=x;w.push_back(x);
    }
    double keep=0;size_t count=0;
    for(;count<w.size()&&keep<p*sum;++count)keep+=w[count];
    double u=std::generate_canonical<double,53>(rng)*keep;
    for(size_t i=0;i<count;++i)if((u-=w[i])<=0)return order[i];
    return order[0];
}

int main(){
    std::mt19937_64 rng(41);
    // Exercise expansion beyond the first 64 tokens and a tie at the cutoff.
    for (const int active : {90,600,3000,5000}) {
        std::vector<float> logits(8192,-30.f);
        for (int i=0;i<active;++i) logits[(i*859)%logits.size()]=0.f;
        auto input=logits;
        std::mt19937_64 fast(19),slow=fast;
        if (step5::choose_token(input,1.,0,.95,0.,fast)!=reference(logits,1.,0,.95,0.,slow) || fast!=slow) {
            std::cerr << "expanded nucleus mismatch with " << active << " active tokens\n";
            return 1;
        }
    }
    std::uniform_real_distribution<float> dist(-25,0);
    for(int n:{33,65,191,1024,128896}){
        for(int row=0;row<8;++row){
            std::vector<float> logits(n);
            for(auto& x:logits)x=row%3==0?0.f:row%3==1?dist(rng):std::round(dist(rng));
            if(row%3==2){logits[0]=INFINITY;logits[1]=NAN;}
            if(row%3==0&&row!=0) logits[n/2]=25.f;
            for(double temp:{0.,.7,1.,2.})for(double p:{.01,.5,.95,1.})for(int k:{0,64})for(double min_p:{0.,.1}){
                auto lhs=logits;
                const uint64_t seed=rng();
                std::mt19937_64 a(seed),b(seed);
                const int fast=step5::choose_token(lhs,temp,k,p,min_p,a);
                const int slow=reference(logits,temp,k,p,min_p,b);
                if(fast!=slow||a!=b){
                    std::cerr<<"sample mismatch n="<<n<<" row="<<row<<" temperature="<<temp<<" p="<<p<<'\n';
                    return 1;
                }
            }
        }
    }
    std::cout << "full-vocabulary nucleus preserves token choices and RNG state\n";
}
