#include "step5_adaptive.hpp"
#include "step5_pack.hpp"
#include "step5_sampling.hpp"
#include <iostream>
#include <sstream>
#include <fstream>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <numeric>
#include <optional>
#include <random>
#include <array>
#include <charconv>
#ifdef MAYA_STEP5_CUDA
#include "step5_model.hpp"
#include <condition_variable>
#include <mutex>
#include <thread>
#include <deque>
#include <atomic>
#include <cstring>

namespace step5 {
using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point a) { return std::chrono::duration<double,std::milli>(Clock::now()-a).count(); }
static int integer(std::string_view s) {
    int value=0;
    auto [end,e]=std::from_chars(s.data(),s.data()+s.size(),value);
    if(e!=std::errc{}||end!=s.data()+s.size())throw std::runtime_error("invalid integer: "+std::string(s));
    return value;
}
static std::vector<int> ids(std::string_view text) {
    std::vector<int> out;
    while(!text.empty()){
        auto end=text.find(',');
        out.push_back(integer(text.substr(0,end)));
        if(end==text.npos)break;
        text.remove_prefix(end+1);
    }
    return out;
}

static MissMode miss_mode(std::string_view s) {
    if(s=="cpu")return MissMode::cpu;
    if(s=="gpu")return MissMode::gpu;
    if(s=="auto")return MissMode::automatic;
    throw std::runtime_error("expert misses must be cpu, gpu or auto");
}

struct Request {
    int n=0,top_k=0,penalty_n=0,think_budget=-1,think_end=-1;
    double temp=0,top_p=1,min_p=0,repeat=1,freq=0,present=0;
    std::optional<uint64_t> seed;
    int spec=4,grouped=-1,pipeline=-1,adaptive=-1,fused=-1,indexed=-1,graphs=-1,gpu_router=-1,misses=-1;
    int mtp_prefill=-1,stage_cache=-1,prefill_cache=-1,prefill_overlap=-1,serial_verify=-1;
    int prefill_repeat=-1,prefill_depth=0,csa_block_topk=-1,prefill_expert_timing=0;
    bool trace_prefill_experts=false,prefill_timing=false,csa_timing=false,verify_topk=false,csa_digest=false;
    int csa_prefill_packed=-1;
    bool csa_workspace_reserve=true,csa_workspace_reset=false,csa_workspace_stats=false;
    bool trace_draft=false;
    bool freeze_experts=false;
    std::vector<int> tokens;
    std::filesystem::path image_file;
};
static Request request(const std::string& line) {
    bool images=line.starts_with("GENI ");
    std::istringstream s(line.substr(images?5:4));
    Request r;
    if(!(s>>r.n)||r.n<0)throw std::runtime_error("invalid generation length");
    for(std::string tok;s>>tok;){
        auto at=tok.find('=');
        if(at==tok.npos){
            if(images&&r.image_file.empty()){r.image_file=tok;continue;}
            if(!r.tokens.empty())throw std::runtime_error("expected a single comma-separated token list");
            r.tokens=ids(tok);continue;
        }
        auto k=tok.substr(0,at),v=tok.substr(at+1);
        auto number=[&]{
            size_t end=0;
            double n=std::stod(v,&end);
            if(end!=v.size()||!std::isfinite(n))throw std::runtime_error("invalid sampling parameter "+k);
            return n;
        };
        if(k=="temperature")r.temp=number();
        else if(k=="top_p")r.top_p=number();
        else if(k=="top_k")r.top_k=integer(v);
        else if(k=="min_p")r.min_p=number();
        else if(k=="seed")r.seed=std::stoull(v);
        else if(k=="spec")r.spec=std::clamp(integer(v),1,4);
        else if(k=="grouped")r.grouped=integer(v);
        else if(k=="pipeline")r.pipeline=integer(v);
        else if(k=="adaptive")r.adaptive=integer(v);
        else if(k=="fused")r.fused=integer(v);
        else if(k=="indexed")r.indexed=integer(v);
        else if(k=="graphs")r.graphs=integer(v);
        else if(k=="gpu_router")r.gpu_router=integer(v);
        else if(k=="misses")r.misses=int(miss_mode(v));
        else if(k=="mtp_prefill")r.mtp_prefill=integer(v);
        else if(k=="mtp_verify"){
            if(v!="serial"&&v!="batch")throw std::runtime_error("mtp_verify must be batch or serial");
            r.serial_verify=v=="serial";
        }
        else if(k=="trace_draft")r.trace_draft=integer(v)!=0;
        else if(k=="stage_cache")r.stage_cache=int(integer(v)!=0);
        else if(k=="prefill_cache")r.prefill_cache=int(integer(v)!=0);
        else if(k=="prefill_overlap")r.prefill_overlap=int(integer(v)!=0);
        else if(k=="trace_prefill_experts")r.trace_prefill_experts=integer(v)!=0;
        else if(k=="prefill_cache_repeat")r.prefill_repeat=int(integer(v)!=0);
        else if(k=="prefill_depth"){
            r.prefill_depth=integer(v);
            if(r.prefill_depth<2||r.prefill_depth>8)throw std::runtime_error("prefill_depth must be 2..8");
        }
        else if(k=="prefill_timing")r.prefill_timing=integer(v)!=0;
        else if(k=="prefill_expert_timing"){
            r.prefill_expert_timing=integer(v);
            if(r.prefill_expert_timing<0||r.prefill_expert_timing>64)
                throw std::runtime_error("prefill_expert_timing must be 0..64");
        }
        else if(k=="csa_timing")r.csa_timing=integer(v)!=0;
        else if(k=="csa_block_topk")r.csa_block_topk=int(integer(v)!=0);
        else if(k=="verify_csa_topk")r.verify_topk=integer(v)!=0;
        else if(k=="csa_prefill_packed")r.csa_prefill_packed=int(integer(v)!=0);
        else if(k=="csa_ids_digest")r.csa_digest=integer(v)!=0;
        else if(k=="csa_workspace_reserve")r.csa_workspace_reserve=integer(v)!=0;
        else if(k=="csa_workspace_reset")r.csa_workspace_reset=integer(v)!=0;
        else if(k=="csa_workspace_stats")r.csa_workspace_stats=integer(v)!=0;
        else if(k=="freeze_experts")r.freeze_experts=integer(v)!=0;
        else if(k=="penalty_last_n")r.penalty_n=integer(v);
        else if(k=="penalty_repeat")r.repeat=number();
        else if(k=="penalty_freq")r.freq=number();
        else if(k=="penalty_present")r.present=number();
        else if(k=="think_budget")r.think_budget=integer(v);
        else if(k=="think_end")r.think_end=integer(v);
    }
    if(r.tokens.empty()||r.temp<0||r.top_k<0||r.top_p<=0||r.top_p>1||r.min_p<0||r.min_p>1||r.repeat<=0)
        throw std::runtime_error("empty prompt or invalid sampling options");
    return r;
}
static int sample(std::vector<float> logits,const Request& r,const std::vector<int>& history,std::mt19937_64& rng) {
    if(r.penalty_n!=0&&(r.repeat!=1||r.freq!=0||r.present!=0)){
        std::map<int,int> count;
        size_t begin=r.penalty_n<0?0:history.size()-std::min(history.size(),size_t(r.penalty_n));
        for(size_t i=begin;i<history.size();++i) if(history[i]>=0)++count[history[i]];
        for(auto [id,n]:count) {
            double v=logits[id];
            logits[id]=float((v<0?v*r.repeat:v/r.repeat)-r.freq*n-r.present);
        }
    }
    return choose_token(logits,r.temp,r.top_k,r.top_p,r.min_p,rng);
}

// Maya vision's file format: SVE1, number of spans, then start/count/width and F32 image rows.
struct Images {
    std::map<int,std::vector<float>> rows;
    Images(const std::filesystem::path& path,int embd,const std::vector<int>& tokens) {
        std::vector<int> positions;
        for (size_t i=0;i<tokens.size();++i) if(tokens[i]<0)positions.push_back(int(i));
        if(path.empty()){
            if(!positions.empty())throw std::runtime_error("image slots require an embedding file");
            return;
        }
        std::ifstream in(path,std::ios::binary);
        int32_t hdr[5];
        size_t used=0;
        while(in.peek()!=EOF){
            if(!in.read(reinterpret_cast<char*>(hdr),sizeof(hdr))||hdr[0]!=0x31455653||
               hdr[1]<=0||hdr[4]!=embd||used+hdr[1]>positions.size()||used+hdr[1]>16384)
                throw std::runtime_error("invalid Step-5 SVE1 image record");
            for(int j=0;j<hdr[1];++j){
                std::vector<float> row(embd);
                if(!in.read(reinterpret_cast<char*>(row.data()),embd*sizeof(float)))
                    throw std::runtime_error("truncated image rows");
                rows.emplace(positions[used++],std::move(row));
            }
        }
        if(!in.is_open()||used!=positions.size()||used==0)
            throw std::runtime_error("image slots do not match the embedding file");
    }
};

struct Session {
    const Pack& p;
    const Options& o;
    Model& m;
    int draft_limit;
    std::vector<int> history;
    std::map<int,std::vector<float>> past_images;
    std::vector<float> current;
    bool cached_draft=false, measuring=false;
    bool cached_fused=false, cached_indexed=false;
    void reset(){history.clear();past_images.clear();current.clear();cached_draft=false;}
    double run(Request r,const std::atomic<bool>& stop) {
        const bool drafting=o.drafting&&draft_limit>0&&r.spec>1;
        const bool serial=drafting&&(r.serial_verify<0?o.serial_verify:r.serial_verify!=0);
        const bool fused=r.fused < 0 ? o.fused_csa : r.fused != 0;
        const bool indexed=r.indexed < 0 ? o.indexed : r.indexed != 0;
        // Both paths can change the cached K/V in later layers and the last logits.
        if((drafting&&!cached_draft)||fused!=cached_fused||indexed!=cached_indexed)reset();
        cached_fused=fused;
        cached_indexed=indexed;
        m.request_paths(r.grouped < 0 ? o.grouped : r.grouped != 0,
                        r.pipeline < 0 ? o.pipeline : r.pipeline != 0,drafting,o.learn&&!measuring&&!r.freeze_experts,
                        fused,indexed,
                        r.graphs < 0 ? o.graphs : r.graphs != 0,
                        r.gpu_router < 0 ? o.gpu_router : r.gpu_router != 0,
                        r.misses < 0 ? o.misses : static_cast<MissMode>(r.misses),
                        r.mtp_prefill < 0 ? o.mtp_prefill : r.mtp_prefill != 0);
        m.begin_stage_cache(r.stage_cache<0 ? o.stage_cache_default : r.stage_cache!=0);
        m.begin_prefill({r.prefill_cache<0 ? o.prefill_cache_mib>0 : r.prefill_cache!=0,r.trace_prefill_experts,
                         r.prefill_overlap<0 ? o.prefill_overlap : r.prefill_overlap!=0,
                         r.prefill_repeat<0 ? o.prefill_repeat : r.prefill_repeat!=0,r.prefill_timing,r.csa_timing,
                         r.csa_block_topk<0 ? o.csa_block_topk : r.csa_block_topk!=0,r.verify_topk,
                         r.prefill_depth?r.prefill_depth:o.prefill_depth,r.prefill_expert_timing,
                         r.csa_prefill_packed<0 ? o.csa_prefill_packed : r.csa_prefill_packed!=0,r.csa_digest,
                         r.csa_workspace_reserve,r.csa_workspace_reset,r.csa_workspace_stats});
        const bool adaptive=drafting&&!measuring&&(r.adaptive < 0 ? o.adaptive : r.adaptive != 0);
        AdaptiveDraft policy(drafting?std::min(draft_limit,r.spec-1):0);
        std::array<int,4> lengths{};
        const int n=int(r.tokens.size());
        if(n>o.context||r.n>o.context-n)throw std::runtime_error("prompt plus generation exceeds Step-5 context");
        for(int tok:r.tokens)if(tok<-1||tok>=p.vocab)throw std::runtime_error("token ID outside vocabulary");
        Images images(r.image_file,p.embd,r.tokens);
        size_t reuse=history.size();
        bool same=reuse<=r.tokens.size() && std::equal(history.begin(),history.end(),r.tokens.begin());
        if(same){
            for(const auto& [pos,row]:past_images) {
                auto it=images.rows.find(pos);
                if(it==images.rows.end()||it->second!=row){same=false;break;}
            }
            for(const auto& [pos,row]:images.rows)
                if(pos<int(reuse)&&!past_images.count(pos)){same=false;break;}
        }
        if(!same){ reset();reuse=0; }
        std::mt19937_64 rng;
        if(r.seed)rng.seed(*r.seed);
        else if(r.n>0&&r.temp>0){
            // No seed means fresh randomness. An explicit seed, including zero
            // on the native wire, must keep the original MT19937-64 sequence.
            std::random_device entropy;
            rng.seed(std::uniform_int_distribution<uint64_t>{}(entropy));
        }
        const auto before=m.counters();
        const auto start=Clock::now();
        for(int at=int(reuse);at<n&&!stop.load();){
            const int count=std::min(m.prefill_span(),n-at);
            std::vector<int> actual(r.tokens.begin()+at,r.tokens.begin()+at+count);
            std::vector<float> embedding;
            for(int i=0;i<count;++i)if(auto it=images.rows.find(at+i);it!=images.rows.end()){
                if(embedding.empty())embedding.resize(size_t(count)*p.embd);
                actual[i]=-1; std::copy(it->second.begin(),it->second.end(),embedding.data()+size_t(i)*p.embd);
                past_images[at+i]=it->second;
            }
            m.forward(actual.data(),count,at,embedding.empty()?nullptr:embedding.data(),n);
            m.draft_sync(actual.data(),count,at);
            m.commit_routes(at+count);
            history.insert(history.end(),r.tokens.begin()+at,r.tokens.begin()+at+count);
            at+=count;
            const auto dt=ms(start);
            std::cout<<"PP "<<at<<' '<<n<<' '<<dt<<' '<<(1000*(at-reuse)/std::max(dt,.001))<<' '<<reuse<<std::endl;
        }
        if(history.size()>reuse)current=m.logits();
        const auto prefill=ms(start);
        const auto old=m.counters();
        if(r.trace_prefill_experts)m.prefill_expert_report();
        if(r.prefill_timing||r.csa_timing||r.verify_topk||r.prefill_expert_timing||r.csa_digest||
           r.csa_workspace_stats)m.prefill_timing_report();
        const auto begin=Clock::now();
        int produced=0,drafted=0,accepted=0,seed=-1,thinking=0;
        bool closed=false;
        double draft_ms=0,verify_ms=0;
        auto stats=[&](double tg){
            const auto now=m.counters();
            const uint64_t cpu=now.cpu-old.cpu,gpu=now.gpu-old.gpu;
            std::cout<<"STAT tok_s="<<1000*produced/std::max(tg,.001)
                     <<" vram_hit="<<(cpu+gpu?double(gpu)/(cpu+gpu):0)
                     <<" cpu="<<double(cpu)/std::max(produced,1)
                     <<" promo="<<double(now.swaps-old.swaps)/std::max(produced,1)
                     <<" draft_acc="<<accepted<<" draft_off="<<drafted
                     <<" draft_ms="<<draft_ms<<" verify_ms="<<verify_ms
                     <<" draft_width="<<policy.width<<" draft_changes="<<policy.changes
                     <<" fused_batches="<<now.fused_batches-before.fused_batches
                     <<" indexed_calls="<<now.indexed_calls-before.indexed_calls
                     <<" csa_select_calls="<<now.csa_select_calls-before.csa_select_calls
                     <<" csa_packed_calls="<<now.csa_packed_calls-before.csa_packed_calls
                     <<" dense_attention_calls="<<now.dense_attention_calls-before.dense_attention_calls
                     <<" graph_replays="<<now.graph_replays-before.graph_replays
                     <<" mtp_prefill_rows="<<now.mtp_prefill_rows-before.mtp_prefill_rows
                     <<" mtp_prefill_pipeline="<<now.mtp_prefill_pipeline-before.mtp_prefill_pipeline
                     <<" mtp_decode_kv_head_rows="<<now.mtp_decode_kv_head_rows-old.mtp_decode_kv_head_rows
                     <<" gpu_routed="<<now.gpu_routed-before.gpu_routed
                     <<" miss_cpu_batches="<<now.miss_cpu_batches-before.miss_cpu_batches
                     <<" miss_gpu_batches="<<now.miss_gpu_batches-before.miss_gpu_batches
                     <<" miss_gpu_rows="<<now.miss_gpu_rows-before.miss_gpu_rows
                     <<" miss_gib="<<double(now.miss_bytes-before.miss_bytes)/(1ull<<30)
                     <<" stage_cache_hits="<<now.stage_cache_hits-old.stage_cache_hits
                     <<" stage_cache_fills="<<now.stage_cache_fills-old.stage_cache_fills
                     <<" stage_cache_saved="<<now.stage_cache_saved-old.stage_cache_saved
                     <<" stage_cache_prefill="<<old.stage_cache_hits-before.stage_cache_hits+old.stage_cache_fills-before.stage_cache_fills
                     <<" prefill_h2d_bytes="<<old.miss_bytes-before.miss_bytes
                     <<" prefill_expert_reads="<<old.prefill_expert_reads-before.prefill_expert_reads
                     <<" prefill_expert_repeats="<<old.prefill_expert_repeats-before.prefill_expert_repeats
                     <<" prefill_expert_repeat_bytes="<<old.prefill_expert_repeat_bytes-before.prefill_expert_repeat_bytes
                     <<" prefill_cache_hits="<<old.prefill_cache_hits-before.prefill_cache_hits
                     <<" prefill_cache_fills="<<old.prefill_cache_fills-before.prefill_cache_fills
                     <<" prefill_cache_saved="<<old.prefill_cache_saved-before.prefill_cache_saved
                     <<" prefill_overlap_batches="<<old.prefill_overlap_batches-before.prefill_overlap_batches
                     <<" prefill_overlap_uploads="<<old.prefill_overlap_uploads-before.prefill_overlap_uploads
                     <<" tg_h2d_bytes="<<now.miss_bytes-old.miss_bytes
                     <<" tg_miss_cpu="<<now.miss_cpu_batches-old.miss_cpu_batches
                     <<" tg_miss_gpu="<<now.miss_gpu_batches-old.miss_gpu_batches
                     <<" draft_len1="<<lengths[1]<<" draft_len2="<<lengths[2]<<" draft_len3="<<lengths[3]<<std::endl;
        };
        int stat_after=16;
        const char* reason="limit";
        while(produced<r.n&&!stop.load()){
            int pos=int(history.size());
            const bool force_end=!closed&&r.think_end>=0&&r.think_end<p.vocab&&r.think_budget>=0&&thinking>=r.think_budget;
            const int tok=force_end?r.think_end:seed>=0?seed:sample(current,r,history,rng);
            seed=-1;
            if(tok==p.eos){
                std::cout<<"T "<<tok<<std::endl;++produced;
                reason="eos";break;
            }
            std::cout<<"T "<<tok<<std::endl;
            ++produced;
            closed|=tok==r.think_end;
            if(!closed)++thinking;
            const int cap=std::min({policy.width,r.n-produced,o.chunk-1,o.context-pos-1});
            const int allowed=(!closed&&r.think_budget>=0)
                ? std::min(cap,r.think_budget-thinking):cap;
            const auto draft_start=Clock::now();
            auto proposals=drafting&&allowed>0&&!stop.load()?m.draft(tok,pos,allowed):std::vector<int>{};
            if(drafting)draft_ms+=ms(draft_start);
            if(r.trace_draft&&!proposals.empty()){
                std::cout<<"DRAFT "<<pos;
                for(int t:proposals)std::cout<<' '<<t;
                std::cout<<'\n';
            }
            drafted+=int(proposals.size());
            if(!proposals.empty())++lengths[proposals.size()];
            const int accepted_before=accepted;
            std::vector<int> verify(1,tok); verify.insert(verify.end(),proposals.begin(),proposals.end());
            const auto verify_start=Clock::now();
            m.forward(verify.data(),serial?1:int(verify.size()),pos);
            int keep=1;
            history.push_back(tok);
            bool ended=false;
            for(int guess:proposals){
                if(stop.load())break;
                current=m.logits(serial?0:keep-1);
                const int next=sample(current,r,history,rng);
                if(next==p.eos){
                    std::cout<<"T "<<next<<std::endl;++produced;
                    if(next==guess)++accepted;
                    reason="eos";ended=true;break;
                }
                if(guess!=next){seed=next;break;}
                std::cout<<"T "<<guess<<std::endl;
                if(serial){
                    // A proposed token only advances the target after acceptance.
                    // Use the ordinary single-row CUDA kernels in the same order
                    // as no-MTP decode, rather than the batched verification path.
                    m.draft_sync(verify.data()+keep-1,1,pos+keep-1);
                    m.commit_routes(pos+keep);
                    m.forward(verify.data()+keep,1,pos+keep);
                }
                ++produced;++accepted;++keep;history.push_back(guess);
                closed|=guess==r.think_end;
                if(!closed)++thinking;
            }
            if(seed<0&&!ended)current=m.logits(serial?0:keep-1);
            m.draft_sync(serial?verify.data()+keep-1:verify.data(),serial?1:keep,serial?pos+keep-1:pos);
            m.commit_routes(pos+keep);
            if(adaptive&&!ended&&!stop.load())policy.observe(int(proposals.size()),accepted-accepted_before);
            verify_ms+=ms(verify_start);
            if(produced>=stat_after){stats(ms(begin));stat_after=produced+16;}
            if(ended)break;
        }
        if(stop.load())reason="cancel";
        double tg=ms(begin);
        auto now=m.counters();
        const uint64_t cpu=now.cpu-old.cpu,gpu=now.gpu-old.gpu;
        stats(tg);
        std::cout<<"DONE "<<produced<<' '<<n<<' '<<prefill<<' '<<tg<<' '<<reason
                 <<' '<<accepted<<' '<<drafted<<' '<<reuse<<' '<<gpu<<' '<<(gpu+cpu)<<std::endl;
        // A cancelled prefill can stop before the new sliding suffix is complete.
        // Force a rebuild if the next request wants MTP from this partial prefix.
        cached_draft=drafting&&history.size()>=size_t(n);
        if(!measuring)try{m.save_profile();}
        catch(const std::exception& e){std::cerr<<"Step-5 profile: "<<e.what()<<'\n';}
        return produced>=8 ? 1000*produced/std::max(tg,.001):0;
    }
};

static int serve(const Pack& p,Options o,int draft,std::vector<int> batch,int gen,
                 const std::filesystem::path& images,const std::filesystem::path& dump,const std::vector<int>& calibration) {
    Model model(p,o);
    if(o.dry_run)return 0;
    Session session{p,o,model,draft,{},{},{}};
    std::atomic<bool> stop=false;
    if(!calibration.empty()){
        if(calibration.size()+24>size_t(o.context))
            throw std::runtime_error("the Step-5 calibration prompt exceeds context");
        // Compare repeat runs at the same placement. Keep the no-draft path unless the
        // measured median-like pair mean leaves a margin for timing noise.
        session.measuring=true;
        const int cap=std::min(draft,3);
        auto trial=[&](int limit){
            session.reset();
            Request r;r.n=24;r.tokens=calibration;r.spec=limit+1;
            std::ostringstream sink;
            struct Restore {
                std::streambuf* old;
                ~Restore(){std::cout.rdbuf(old);}
            } restore{std::cout.rdbuf(sink.rdbuf())};
            return session.run(std::move(r),stop);
        };
        trial(0); // warm the mapped CPU experts and CUDA code before timing
        std::array<double,4> rates{};
        for(int i=0;i<=cap;++i)rates[i]+=trial(i);
        for(int i=cap;i>=0;--i)rates[i]+=trial(i);
        int selected=0;
        double best=rates[0]*1.05;
        for(int i=0;i<=cap;++i){
            std::fprintf(stderr,"INFO Step-5 drafting trial %d: %.3f tok/s at fixed placement\n",i,rates[i]/2);
            if(i&&rates[0]>0 && rates[i]>best){selected=i;best=rates[i];}
        }
        session.reset();session.measuring=false;session.draft_limit=selected;
        o.drafting=selected>0;
        std::fprintf(stderr,"INFO Step-5 selected %d draft tokens\n",selected);
    }
    if(!batch.empty()){
        Request r;r.n=gen;r.tokens=std::move(batch);r.image_file=images;
        session.run(std::move(r),stop);
        if(!dump.empty()){
            std::ofstream out(dump,std::ios::binary);
            out.write(reinterpret_cast<const char*>(session.current.data()),session.current.size()*sizeof(float));
            if(!out)throw std::runtime_error("cannot write Step-5 logits");
        }
        return 0;
    }
    std::ofstream trace;
    if(!dump.empty()){
        trace.open(dump,std::ios::binary);
        if(!trace)throw std::runtime_error("cannot open Step-5 logits trace");
    }
    std::mutex lock;
    std::condition_variable cv;
    using Cancel=std::shared_ptr<std::atomic<bool>>;
    std::deque<std::pair<std::string,Cancel>> input;
    bool eof=false;
    std::thread reader([&]{
        Cancel last;
        for(std::string line;std::getline(std::cin,line);){
            if(line=="STOP"){if(last)*last=true;continue;}
            bool quit=line=="QUIT";
            last=std::make_shared<std::atomic<bool>>(false);
            {std::lock_guard g(lock);input.emplace_back(std::move(line),last);}
            cv.notify_one();
            if(quit)break;
        }
        {std::lock_guard g(lock);eof=true;}
        cv.notify_one();
    });
    const char* swa=o.uses_q8(true)?"q8":"f16",*csa=o.uses_q8(false)?"q8":"f16";
    std::cout<<"INFO engine_kind=step5 kv="<<(o.uses_q8(true)==o.uses_q8(false)?swa:"mixed")
             <<" kv_swa="<<swa<<" kv_csa="<<csa<<" mtp="<<int(o.drafting)
             <<" mtp_verify="<<(o.serial_verify?"serial":"batch")
             <<" bf16_boundaries="<<int(o.bf16_boundaries)
             <<" attention_mode="<<(o.dense_attention?"dense":"csa")
             <<" drafting="<<(o.drafting?"mtp":"off")<<" adaptive_mtp="<<int(o.drafting&&o.adaptive)
             <<" fused_csa="<<int(o.fused_csa)<<" indexed_attention="<<int(o.indexed)<<" cuda_graphs="<<int(o.graphs)
             <<" gpu_router="<<int(o.gpu_router)<<" mtp_prefill="<<int(o.mtp_prefill)
             <<" expert_batch_profile="<<int(o.drafting&&!o.batch_profile.empty())<<" expert_misses="
             <<(o.misses==MissMode::automatic?"auto":o.misses==MissMode::gpu?"gpu":"cpu")
             <<" expert_stage_cache_mib="<<o.stage_cache_mib
             <<" expert_stage_cache_default="<<int(o.drafting&&o.stage_cache_default)
             <<" prefill_expert_cache_mib="<<o.prefill_cache_mib
             <<" prefill_expert_overlap="<<int(o.prefill_overlap)
             <<" prefill_cache_repeat="<<int(o.prefill_repeat)
             <<" prefill_pipeline_depth="<<o.prefill_depth
             <<" csa_block_topk="<<int(o.csa_block_topk)
             <<" csa_prefill_packed="<<int(o.csa_prefill_packed);
    if(!o.dense_attention)std::cout<<" csa_formula=stepfun";
    if(o.drafting)std::cout<<" drafter_gpu="<<model.cuda_device()<<" draft_heads="<<p.mtp<<" draft_max="<<session.draft_limit;
    std::cout<<'\n';
    model.memory_report();
    std::cout<<"READY "<<o.context<<" stop"<<std::endl;
    while(true){
        std::string line;
        Cancel cancel;
        {
            std::unique_lock g(lock);
            cv.wait(g,[&]{return eof||!input.empty();});
            if(input.empty())break;
            line=std::move(input.front().first);cancel=std::move(input.front().second);input.pop_front();
        }
        if(line=="QUIT")break;
        if(line=="WRAP"){session.reset();std::cout<<"OK"<<std::endl;continue;}
        if(!line.starts_with("GEN ")&&!line.starts_with("GENI ")){std::cout<<"ERR unsupported Step-5 command"<<std::endl;continue;}
        try{
            session.run(request(line),*cancel);
            if(trace.is_open()&&!cancel->load()&&!session.current.empty()){
                trace.write(reinterpret_cast<const char*>(session.current.data()),session.current.size()*sizeof(float));
                trace.flush();
                if(!trace)throw std::runtime_error("cannot write Step-5 logits trace");
            }
        }
        catch(const std::exception& e){session.reset();std::cout<<"ERR "<<e.what()<<"\nDONE 0 0 0 0 error 0 0 0 0 0"<<std::endl;}
    }
    reader.join();
    return 0;
}
} // namespace step5
#endif

int main(int argc,char** argv) {
    try {
        std::filesystem::path model,drafter,pack;
        bool check=false;
#ifdef MAYA_STEP5_CUDA
        step5::Options opt;
        std::vector<int> batch;
        std::filesystem::path images,dump;
        int gen=1,draft=3;
        bool no_batch_profile=false;
        enum class Drafting { available, off, fixed, measure };
        auto drafting=Drafting::available;
        std::filesystem::path calibrate;
#endif
        for(int i=1;i<argc;++i){
            std::string a=argv[i];
            auto next=[&](){if(i+1>=argc)throw std::runtime_error(a+" needs a value");return std::string(argv[++i]);};
            if(a=="--check")check=true;
            else if(a=="--model")model=next();
            else if(a=="--pack")pack=next();
            else if(a=="--drafter")drafter=next();
#ifdef MAYA_STEP5_CUDA
            else if(a=="--serve") {}
            else if(a=="--plan")opt.dry_run=true;
            else if(a=="--bf16-boundaries")opt.bf16_boundaries=true;
            else if(a=="--mtp-verify"){
                auto v=next();
                if(v!="serial"&&v!="batch")throw std::runtime_error("--mtp-verify batch|serial");
                opt.serial_verify=v=="serial";
            }
            else if(a=="--max-context")opt.context=step5::integer(next());
            else if(a=="--chunk")opt.chunk=step5::integer(next());
            else if(a=="--cpu-threads")opt.threads=step5::integer(next());
            else if(a=="--reserve-mib")opt.reserve_mib=step5::integer(next());
            else if(a=="--gpus")opt.gpus=step5::ids(next());
            else if(a=="--layer-split"){
                const auto split=next();
                if(split=="auto")opt.layer_starts.clear();
                else{
                    if(split.empty()||split.back()==',')throw std::runtime_error("--layer-split expects auto or comma-separated layer starts");
                    opt.layer_starts=step5::ids(split);
                }
            }
            else if(a=="--profile")opt.profile=next();
            else if(a=="--expert-batch-profile")opt.batch_profile=next();
            else if(a=="--no-expert-batch-profile")no_batch_profile=true;
            else if(a=="--expert-batch-gpu")opt.batch_profile_gpu=step5::integer(next());
            else if(a=="--no-learn")opt.learn=false;
            else if(a=="--separate-experts")opt.grouped=false;
            else if(a=="--no-prefill-pipeline")opt.pipeline=false;
            else if(a=="--no-mtp-prefill-opt")opt.mtp_prefill=false;
            else if(a=="--no-route-overlap")opt.route_overlap=false;
            else if(a=="--adaptive-mtp")opt.adaptive=true;
            else if(a=="--fused-csa")opt.fused_csa=true;
            else if(a=="--attention-mode"){
                auto mode=next();
                if(mode!="csa"&&mode!="dense")throw std::runtime_error("--attention-mode must be csa or dense");
                opt.dense_attention=mode=="dense";
            }
            else if(a=="--indexed-attention")opt.indexed=true;
            else if(a=="--cuda-graphs")opt.graphs=true;
            else if(a=="--gpu-router")opt.gpu_router=true;
            else if(a=="--expert-misses")opt.misses=step5::miss_mode(next());
            else if(a=="--expert-stage-cache-mib"||a=="--stage-cache-test-mib"){
                opt.stage_cache_mib=step5::integer(next());
                if(opt.stage_cache_mib<0||opt.stage_cache_mib>1024)throw std::runtime_error(a+" must be 0..1024");
                opt.stage_cache_default=a=="--expert-stage-cache-mib"&&opt.stage_cache_mib>0;
            }
            else if(a=="--prefill-expert-cache-mib"){
                opt.prefill_cache_mib=step5::integer(next());
                if(opt.prefill_cache_mib<0||opt.prefill_cache_mib>1024)throw std::runtime_error(a+" must be 0..1024");
            }
            else if(a=="--prefill-cache-repeat")opt.prefill_repeat=true;
            else if(a=="--prefill-pipeline-depth"){
                opt.prefill_depth=step5::integer(next());
                if(opt.prefill_depth<2||opt.prefill_depth>8)throw std::runtime_error(a+" must be 2..8");
            }
            else if(a=="--csa-block-topk")opt.csa_block_topk=true;
            else if(a=="--csa-prefill-packed")opt.csa_prefill_packed=true;
            else if(a=="--prefill-expert-overlap")opt.prefill_overlap=true;
            else if(a=="--no-prefill-expert-overlap")opt.prefill_overlap=false;
            else if(a=="--mtp")drafting=Drafting::fixed;
            else if(a=="--draft")draft=step5::integer(next());
            else if(a=="--calibrate-ids")calibrate=next();
            else if(a=="--drafting"){
                auto mode=next();
                if(mode!="off"&&mode!="mtp"&&mode!="auto")throw std::runtime_error("--drafting must be off, mtp or auto");
                drafting=mode=="off"?Drafting::off:mode=="auto"?Drafting::measure:Drafting::fixed;
            }
            else if(a=="--kv"||a=="--kv-swa"||a=="--kv-csa"){
                auto v=next();
                if(v!="q8"&&v!="f16")throw std::runtime_error(a+" q8|f16");
                if(a=="--kv-swa")opt.q8_swa=v=="q8";
                else if(a=="--kv-csa")opt.q8_csa=v=="q8";
                else opt.q8=v=="q8";
            }
            else if(a=="--ids"){
                auto v=next();
                if(v.starts_with('@')){std::ifstream in(v.substr(1));std::getline(in,v);}
                batch=step5::ids(v);
            }
            else if(a=="--gen")gen=step5::integer(next());
            else if(a=="--images")images=next();
            else if(a=="--dump-logits")dump=next();
#endif
            else throw std::runtime_error("unknown argument "+a);
        }
        if(!pack.empty()){
            if(!model.empty())throw std::runtime_error("select --model or --pack");
            std::ifstream in(pack/"model.txt");std::string file;std::getline(in,file);
            if(file.empty())throw std::runtime_error("missing Step-5 pack model.txt");
            model=file;
        }
        if(model.empty())throw std::runtime_error("usage: maya-step5 --model FIRST.gguf [--check | --plan | --serve]");
        step5::Pack p(model,drafter);
        if(check){
            std::cout<<"Step-5: "<<p.paths.size()<<" file(s), "<<p.tensors.size()<<" tensors, "
                     <<p.trunk<<" layers, "<<(p.has_mtp?p.mtp:0)<<" MTP blocks, "
                     <<p.experts<<" experts, "<<p.used<<" active, "<<p.vocab<<" tokens\n";
            return 0;
        }
#ifdef MAYA_STEP5_CUDA
        if(draft<0||draft>3||opt.threads<0||gen<0)throw std::runtime_error("invalid draft size, CPU thread count or generation length");
        if(opt.profile.empty()&&!pack.empty())opt.profile=pack/"expert-hot.bin";
        opt.drafting=draft>0&&(drafting==Drafting::available?p.has_mtp:drafting!=Drafting::off);
        if(no_batch_profile){
            opt.batch_profile.clear();opt.batch_profile_gpu=-1;
        }else if(opt.drafting&&opt.batch_profile.empty()&&!opt.profile.empty()){
            opt.batch_profile=opt.profile;
            opt.batch_profile.replace_extension(".mtp-batches.bin");
        }
        std::vector<int> calibration;
        if(drafting==Drafting::measure&&opt.drafting&&!opt.dry_run){
            if(calibrate.empty()&&!pack.empty())calibrate=pack/"draft-calibration.ids";
            std::ifstream in(calibrate);
            std::string text;
            if(!std::getline(in,text)||text.empty())
                throw std::runtime_error("--drafting auto needs --calibrate-ids FILE, or draft-calibration.ids in its pack");
            calibration=step5::ids(text);
        }
        return step5::serve(p,opt,draft,std::move(batch),gen,images,dump,calibration);
#else
        throw std::runtime_error("CUDA runtime is not built");
#endif
    } catch(const std::exception& e){std::cerr<<"maya-step5: "<<e.what()<<'\n';return 1;}
}
