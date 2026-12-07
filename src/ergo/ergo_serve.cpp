#include "ergo_cuda.hpp"
#include "../step5/step5_sampling.hpp"

#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <fstream>
#include <iostream>
#include <mutex>
#include <optional>
#include <sstream>
#include <thread>

namespace ergo {
namespace {
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now()-t).count();
}
template <typename I> I integer(std::string_view s) {
    I n{};
    auto [e, ec] = std::from_chars(s.data(), s.data() + s.size(), n);
    if (ec != std::errc{} || e != s.data() + s.size()) throw std::runtime_error("invalid integer: " + std::string(s));
    return n;
}
struct Request {
    int length{}, top_k{}, penalty_n{}, think_budget{-1}, think_end{-1};
    double temperature{}, top_p{1}, min_p{}, repeat{1}, freq{}, present{};
    std::optional<uint64_t> seed;
    std::optional<PrefillAttention> attention;
    std::optional<PrefillExperts> experts;
    std::optional<PrefillMxfp8> mxfp8;
    std::optional<int> pipeline;
    bool reuse_expert_up{true};
    std::vector<int> tokens;

    static Request parse(const std::string& line, int vocab, int context) {
        Request r;
        std::istringstream in(line.substr(4));
        std::string item;
        if (!(in >> item)) throw std::runtime_error("missing generation length");
        r.length = integer<int>(item);
        while (in >> item) {
            const auto eq = item.find('=');
            if (eq == std::string::npos) {
                if (!r.tokens.empty()) throw std::runtime_error("expected one prompt token list");
                std::string_view list = item;
                while (true) {
                    const auto comma = list.find(',');
                    const int token = integer<int>(list.substr(0, comma));
                    if (token < 0 || token >= vocab) throw std::runtime_error("Ergo token ID out of range");
                    r.tokens.push_back(token);
                    if (r.tokens.size() > size_t(context)) throw std::runtime_error("Ergo prompt exceeds context");
                    if (comma == list.npos) break;
                    list.remove_prefix(comma+1);
                }
                continue;
            }
            const auto key = item.substr(0,eq), v = item.substr(eq+1);
            const auto real = [&] {
                size_t used = 0;
                const double n = std::stod(v, &used);
                if (used != v.size() || !std::isfinite(n)) throw std::runtime_error("invalid " + key);
                return n;
            };
            if (key == "temperature") r.temperature = real();
            else if (key == "top_p") r.top_p = real();
            else if (key == "min_p") r.min_p = real();
            else if (key == "top_k") r.top_k = integer<int>(v);
            else if (key == "seed") r.seed = integer<uint64_t>(v);
            else if (key == "penalty_last_n") r.penalty_n = integer<int>(v);
            else if (key == "penalty_repeat") r.repeat = real();
            else if (key == "penalty_freq") r.freq = real();
            else if (key == "penalty_present") r.present = real();
            else if (key == "think_budget") r.think_budget = integer<int>(v);
            else if (key == "think_end") r.think_end = integer<int>(v);
            else if (key == "prefill_attention") r.attention = parse_prefill_attention(v);
            else if (key == "prefill_experts") r.experts = parse_prefill_experts(v);
            else if (key == "prefill_mxfp8") r.mxfp8 = parse_prefill_mxfp8(v);
            else if (key == "decode_expert_up") {
                if (v!="reference" && v!="reuse") throw std::runtime_error("decode_expert_up needs reference or reuse");
                r.reuse_expert_up = v=="reuse";
            }
            else if (key == "prefill_pipeline") {
                r.pipeline = integer<int>(v);
                if (*r.pipeline<1 || *r.pipeline>8) throw std::runtime_error("prefill_pipeline must be in [1,8]");
            }
        }
        if (r.tokens.empty() || r.length < 0 || r.length > context - int(r.tokens.size()))
            throw std::runtime_error("empty Ergo prompt or prompt plus generation exceeds context");
        if (r.temperature < 0 || r.top_k < 0 || r.min_p < 0 || r.min_p > 1 || r.top_p <= 0 ||
            r.top_p > 1 || r.repeat <= 0 || r.think_end >= vocab)
            throw std::runtime_error("invalid Ergo sampling options");
        return r;
    }
};

struct Session {
    const Pack& pack;
    Model& model;
    ExpertProfile* profile;
    int context;
    std::ostream* trace;
    std::ostream* logits_out;
    std::filesystem::path split_record;
    int draft_max, prefill_batch, pipeline_default;
    bool batch_verify;
    float min_confidence;
    PrefillAttention attention_default, attention_active;
    PrefillExperts expert_default, expert_active;
    PrefillMxfp8 mxfp8_default, mxfp8_active;
    std::vector<int> history;
    std::vector<float> logits;
    size_t high_water{}; // furthest committed end since the last full replay

    void run(const std::string& line, const std::atomic<bool>& cancel) {
        const auto r = Request::parse(line,pack.vocab,context);
        model.set_decode_expert_up_reuse(r.reuse_expert_up);
        const int pipeline = r.pipeline.value_or(pipeline_default);
        if (pipeline>1 && !model.has_prefill_pipeline())
            throw std::runtime_error("prefill_pipeline overlap needs an active multi-GPU pipeline at launch");
        const auto expert_mode = r.experts.value_or(expert_default);
        if (expert_mode==PrefillExperts::grouped && expert_default==PrefillExperts::reference)
            throw std::runtime_error("grouped prefill experts need workspace reserved at launch");
        if (expert_mode!=expert_active) {
            // Device-side sigmoid rounding can change the materialized prefix.
            if (prefill_gpu_router_requested()) history.clear();
            expert_active=expert_mode;
            model.set_prefill_experts(expert_mode);
        }
        const auto mxfp8 = r.mxfp8.value_or(mxfp8_default);
        if (mxfp8==PrefillMxfp8::grouped && mxfp8_default==PrefillMxfp8::reference)
            throw std::runtime_error("grouped prefill MXFP8 needs workspace reserved at launch");
        if (mxfp8!=mxfp8_active) {
            history.clear();
            mxfp8_active=mxfp8;
            model.set_prefill_mxfp8(mxfp8);
        }
        const auto attention = r.attention.value_or(attention_default);
        if (attention!=PrefillAttention::reference && attention_default==PrefillAttention::reference)
            throw std::runtime_error("batched prefill attention needs workspace reserved at launch");
        if (attention!=attention_active) {
            history.clear();
            attention_active=attention;
            model.set_prefill_attention(attention);
        }
        const auto start = Clock::now();
        // A second rewind must respect rows overwritten before the first rewind.
        high_water = history.empty() ? 0 : std::max(high_water,history.size());
        const auto match = std::mismatch(history.begin(),history.end(),r.tokens.begin(),r.tokens.end());
        size_t reuse = size_t(match.first-history.begin());
        if (reuse < history.size()) {
            if (!reuse || high_water-reuse > max_tail_rewind) {
                reuse = high_water = 0;
            } else if (reuse == r.tokens.size()) {
                model.restore_logits(int(reuse)-1,logits);
            }
            history.resize(reuse);
        }
        const int n = int(r.tokens.size());
        const auto start_pp = model.stats();
        const auto start_pp_gpu = model.stats_by_device();
        model.set_expert_phase(false);
        int pairs = 0;
        if (reuse == r.tokens.size())
            std::cout << "PP " << n << ' ' << n << ' ' << elapsed(start) << " 0 " << reuse << std::endl;
        for (int i = int(reuse); i < n && !cancel.load();) {
            const int chunks=std::min(pipeline,(n-i)/prefill_batch);
            const int count = chunks>=2 ? chunks*prefill_batch : std::min(prefill_batch,n-i);
            auto result = i+count == n ? std::span(logits) : std::span<float>{};
            const auto next = std::span(r.tokens).subspan(i,count);
            if (chunks>=2) {
                model.prefill_wave(next,i,result);
                pairs+=chunks/2;
            } else if (count > 1) {
                model.eval_batch(next,i,result,false,trace);
                model.commit_batch(count);
            } else model.step(next.front(),i,result,trace);
            history.insert(history.end(),next.begin(),next.end());
            i += count;
            if (i == n || count > 1 || (i-1-int(reuse))%8 == 0) {
                const double t = elapsed(start);
                std::cout << "PP " << i << ' ' << n << ' ' << t << ' '
                          << 1000.*double(i-int(reuse))/std::max(t,.001) << ' ' << reuse;
                prefill_stats(std::cout,model.stats(),start_pp,pairs);
                std::cout << std::endl;
            }
        }
        if (history.size() < r.tokens.size()) history.clear(); // cancelled before final logits
        const auto before = model.stats();
        const auto before_gpu = model.stats_by_device();
        const double pp = elapsed(start);
        if (pipeline>1) std::cout << "PP_PIPELINE pairs=" << pairs << std::endl;
        const auto begin = Clock::now();
        model.set_expert_phase(true);
        const uint64_t seed = r.seed ? *r.seed : (uint64_t(std::random_device{}()) << 32) ^ std::random_device{}();
        std::mt19937_64 rng(seed);
        const auto* eos = pack.shards.front()->get("tokenizer.ggml.eos_token_id");
        const auto* eot = pack.shards.front()->get("tokenizer.ggml.eot_token_id");
        int produced = 0;
        bool closed = false, ended = false;
        int offered = 0, accepted = 0, attempts = 0, batches = 0;
        std::vector<Proposal> pending;
        size_t next = 0;
        std::vector<float> adjusted(size_t(pack.vocab));
        std::vector<float> verify_logits;
        std::optional<int> next_anchor;
        auto sample = [&](std::span<const float> scores) {
            if (!closed && r.think_end >= 0 && produced == r.think_budget) return r.think_end;
            std::copy(scores.begin(),scores.end(),adjusted.begin());
            if (r.penalty_n && (r.repeat != 1 || r.freq != 0 || r.present != 0)) {
                std::map<int,int> counts;
                const size_t window = r.penalty_n < 0 ? history.size() : std::min(history.size(),size_t(r.penalty_n));
                for (auto it = history.end()-std::ptrdiff_t(window); it != history.end(); ++it) ++counts[*it];
                for (const auto& [id, count] : counts) {
                    const double v = adjusted[id];
                    adjusted[id] = float((v < 0 ? v*r.repeat : v/r.repeat)-count*r.freq-r.present);
                }
            }
            return step5::choose_token(adjusted,r.temperature,r.top_k,r.top_p,r.min_p,rng);
        };
        auto emit = [&](int tok) {
            ended = (eos && uint64_t(tok) == eos->u) || (eot && uint64_t(tok) == eot->u);
            ++produced;
            std::cout << "T " << tok << std::endl;
            closed |= tok == r.think_end;
        };
        auto propose = [&](int tok) {
            auto result = model.propose(tok,int(history.size()),std::min(draft_max,r.length-produced),min_confidence);
            ++attempts;
            offered += int(result.size());
            if (trace) {
                *trace << "draft " << history.size() << ' ' << tok;
                for (const auto& proposal : result) *trace << ' ' << proposal.token << ':' << proposal.confidence;
                *trace << '\n';
            }
            return result;
        };
        while (produced < r.length && !cancel.load()) {
            const int tok = next_anchor ? *next_anchor : sample(logits);
            next_anchor.reset();
            emit(tok);
            if (batch_verify) {
                if (ended) break;
                pending = produced < r.length && !cancel.load() ? propose(tok) : std::vector<Proposal>{};
                const int start = int(history.size());
                if (pending.empty()) {
                    model.step(tok,start,logits,trace);
                    history.push_back(tok);
                } else {
                    const int count = 1+int(pending.size());
                    std::array<int,max_draft_block+1> block{};
                    block[0] = tok;
                    for (int j = 1; j < count; ++j) block[j] = pending[j-1].token;
                    verify_logits.resize(size_t(pack.vocab)*count);
                    model.eval_batch(std::span(block).first(count),start,verify_logits,true,trace);
                    ++batches;
                    history.push_back(tok);
                    int prefix = 1;
                    const auto row = [&](int j) { return std::span(verify_logits).subspan(size_t(j)*pack.vocab,pack.vocab); };
                    while (prefix < count && !cancel.load()) {
                        const int wanted = sample(row(prefix-1));
                        if (wanted != block[prefix]) {
                            // Carry the already sampled replacement so rejection never draws twice.
                            next_anchor = wanted;
                            break;
                        }
                        ++accepted;
                        emit(wanted);
                        if (ended) break; // EOS is emitted but not materialized, like serial verify.
                        ++prefix;
                        history.push_back(wanted);
                    }
                    model.commit_batch(prefix);
                    auto final = row(prefix-1);
                    std::copy(final.begin(),final.end(),logits.begin());
                    if (trace) *trace << "verify " << start << ' ' << count << ' ' << prefix << '\n';
                }
                if (ended) break;
                // A batch can cross a monitor interval without ending exactly on it.
                report(before,start_pp,before_gpu,start_pp_gpu,produced,elapsed(begin),accepted,offered,attempts,batches,pairs);
                continue;
            }
            const bool match = next < pending.size() && tok == pending[next].token;
            if (match) { ++accepted; ++next; }
            if (ended) break;
            if (!match) {
                pending.clear();
                next = 0;
                // This is a serial, distribution-preserving verifier. Only the target sample is
                // committed. The drafter works on independent noise rows so a miss needs no KV rewind.
                if (draft_max && produced < r.length && !cancel.load()) pending = propose(tok);
            }
            // Keep the emitted token in the cache so the next request can extend it.
            model.step(tok,int(history.size()),logits,trace);
            history.push_back(tok);
            if (produced == 1 || produced%16 == 0)
                report(before,start_pp,before_gpu,start_pp_gpu,produced,elapsed(begin),accepted,offered,attempts,batches,pairs);
        }
        const double tg = elapsed(begin);
        auto now = model.stats();
        report(before,start_pp,before_gpu,start_pp_gpu,produced,tg,accepted,offered,attempts,batches,pairs);
        if (logits_out && !cancel.load()) {
            logits_out->write(reinterpret_cast<const char*>(logits.data()),
                              std::streamsize(logits.size() * sizeof(float)));
            logits_out->flush();
            if (!*logits_out) throw std::runtime_error("cannot write Ergo logits");
        }
        if (profile && profile->learning() && !cancel.load()) {
            try { profile->save(); }
            catch (const std::exception& e) { std::cout << "NOTE Ergo expert profile not saved: " << e.what() << '\n'; }
        }
        if (!split_record.empty() && produced>0 && !cancel.load()) {
            auto tmp=split_record;
            tmp += ".tmp-" + std::to_string(Clock::now().time_since_epoch().count());
            try {
                std::ofstream out(tmp);
                model.write_tg_split(out);
                out.close();
                if (!out) throw std::runtime_error("cannot write "+tmp.string());
                std::filesystem::rename(tmp,split_record);
            } catch (const std::exception& e) {
                std::error_code ec;
                std::filesystem::remove(tmp,ec);
                std::cout << "NOTE Ergo TG split trace not saved: " << e.what() << '\n';
            }
        }
        std::cout << "DONE " << produced << ' ' << n << ' ' << pp << ' ' << tg << ' '
                  << (cancel.load() ? "cancel" : ended ? "eos" : "length")
                  << ' ' << accepted << ' ' << offered << ' ' << reuse << ' ' << now.hit-before.hit << ' '
                  << now.hit-before.hit + now.staged-before.staged << std::endl;
        if (trace && !cancel.load()) {
            // Complete final logits for the numeric oracle, in vocabulary order.
            *trace << "logits";
            for (float v : logits) *trace << ' ' << v;
            *trace << '\n' << std::flush;
        }
    }

    static void prefill_stats(std::ostream& out, ExpertStats after, ExpertStats start, int pairs) {
        const auto gpu = after.hit-start.hit, staged = after.staged-start.staged;
        out << " pp_gpu=" << gpu << " pp_staged=" << staged
            << " pp_uploads=" << after.uploads-start.uploads
            << " pp_expert_mib=" << double(after.bytes-start.bytes)/MiB
            << " pp_cache_hits=" << after.pp_cache_hits-start.pp_cache_hits
            << " pp_mxfp8_batches=" << after.pp_mxfp8_batches-start.pp_mxfp8_batches
            << " pp_route_checked=" << after.pp_route_checked-start.pp_route_checked
            << " pp_route_id_diffs=" << after.pp_route_id_diffs-start.pp_route_id_diffs
            << " pp_route_gain_diffs=" << after.pp_route_gain_diffs-start.pp_route_gain_diffs
            << " pp_swa_batches=" << after.pp_swa_batches-start.pp_swa_batches
            << " pp_tiled_batches=" << after.pp_tiled_batches-start.pp_tiled_batches
            << " pp_device_routes=" << after.pp_device_routes-start.pp_device_routes
            << " pp_quant_batches=" << after.pp_quant_batches-start.pp_quant_batches
            << " pp_pipeline_pairs=" << pairs
            << " pp_group_calls=" << after.pp_group_calls-start.pp_group_calls
            << " pp_group_rows=" << after.pp_group_rows-start.pp_group_rows;
    }

    void report(ExpertStats before,ExpertStats start_pp,std::span<const ExpertStats> before_gpu,
                std::span<const ExpertStats> start_pp_gpu,int produced,double tg,int accepted,int offered,
                int attempts,int batches,int pairs) const {
        const auto s = model.stats();
        const auto gpu = s.hit-before.hit, staged = s.staged-before.staged, total = gpu+staged;
        const auto cache = s.cache_hits-before.cache_hits;
        std::cout << "STAT tok_s=" << 1000.*produced/std::max(tg,.001)
                  << " ms_tok=" << (produced ? tg/produced : 0.)
                  << " vram_hit=" << (total ? double(gpu)/double(total) : 0.)
                  << " staged=" << double(staged)/std::max(produced,1)
                  << " gpu=" << double(gpu)/std::max(produced,1)
                  << " expert_stage_mib=" << double(s.bytes-before.bytes)/MiB
                  << " expert_uploads=" << s.uploads-before.uploads
                  << " expert_static_hits=" << gpu-cache << " expert_cache_hits=" << cache;
        prefill_stats(std::cout,before,start_pp,pairs);
        if (draft_max)
            std::cout << " ds_attempts=" << attempts << " ds_accepted=" << accepted << " ds_offered=" << offered;
        if (batch_verify) std::cout << " ds_batches=" << batches;
        const auto cards = model.stats_by_device();
        uint64_t reused_up = 0;
        for (size_t i=0; i<cards.size(); ++i) {
            const auto& g=cards[i]; const auto& tg=before_gpu[i]; const auto& pp=start_pp_gpu[i];
            std::cout << " tg_gpu" << i << "_uploads=" << g.uploads-tg.uploads
                      << " tg_gpu" << i << "_h2d_mib=" << double(g.bytes-tg.bytes)/MiB
                      << " tg_gpu" << i << "_upload_host_ms=" << double(g.stage_host_ns-tg.stage_host_ns)/1.e6
                      << " tg_gpu" << i << "_step_ms=" << double(g.decode_device_ns-tg.decode_device_ns)/1.e6
                      << " tg_gpu" << i << "_kv_split=" << g.tg_kv_split-tg.tg_kv_split
                      << " tg_gpu" << i << "_kv_tiled=" << g.tg_kv_tiled-tg.tg_kv_tiled
                      << " tg_gpu" << i << "_graph_layers=" << g.tg_graph_layers-tg.tg_graph_layers
                      << " tg_gpu" << i << "_shared_ffn_layers=" << g.tg_shared_ffn_layers-tg.tg_shared_ffn_layers
                      << " tg_gpu" << i << "_load_overlap_layers=" << g.tg_load_overlap_layers-tg.tg_load_overlap_layers
                      << " pp_gpu" << i << "_uploads=" << tg.uploads-pp.uploads
                      << " pp_gpu" << i << "_h2d_mib=" << double(tg.bytes-pp.bytes)/MiB;
            if (const auto samples=g.tg_samples-tg.tg_samples; samples) {
                std::cout << " tg_gpu" << i << "_sample_tokens=" << samples;
                for (size_t phase=0; phase<tg_phase_names.size(); ++phase)
                    std::cout << " tg_gpu" << i << "_cuda_" << tg_phase_names[phase] << "_ms="
                              << g.tg_sample_ms[phase]-tg.tg_sample_ms[phase];
                const auto delta=[&](TgPhase p) {
                    return g.tg_sample_ms[size_t(p)]-tg.tg_sample_ms[size_t(p)];
                };
                std::cout << " tg_gpu" << i << "_cuda_attention_ms="
                          << delta(TgPhase::qkv)+delta(TgPhase::attention_kv)+delta(TgPhase::attention_out);
            }
            reused_up += g.decode_up_reused-tg.decode_up_reused;
        }
        std::cout << " decode_up_reused=" << reused_up
                  << " gpu_routed_layers=" << s.gpu_routed_layers-before.gpu_routed_layers;
        std::cout << std::endl;
    }
};
} // namespace

int serve(const Pack& p, int context, uint64_t reserve, const std::vector<int>& split, std::string_view trace_path,
          std::string_view logits_path, const DraftPack* draft, int draft_max, float min_confidence,
          int prefill_batch, bool batch_verify, ExpertProfile* profile, int cache_slots, int prefill_cache_slots,
          PrefillAttention attention, int pipeline, PrefillExperts experts, PrefillMxfp8 mxfp8, bool profile_residency,
          const std::filesystem::path& split_record) {
    std::ofstream trace, logits_out;
    if (!trace_path.empty()) {
        trace.open(std::string(trace_path));
        if (!trace) throw std::runtime_error("cannot open Ergo diagnostic trace");
        trace.precision(9);
    }
    if (!logits_path.empty()) {
        logits_out.open(std::string(logits_path),std::ios::binary);
        if (!logits_out) throw std::runtime_error("cannot open Ergo logits output");
    }
    prefill_batch = std::min(prefill_batch,context);
    Model model(p,context,reserve,split,draft,std::max(prefill_batch,batch_verify ? draft_max+1 : 1),
                profile,cache_slots,prefill_cache_slots,attention,pipeline>1 && !trace.is_open(),experts,mxfp8,
                profile_residency,!split_record.empty(),batch_verify);
    const int active_pipeline = model.has_prefill_pipeline() ? pipeline : 1;
    if (pipeline!=active_pipeline)
        std::cout << "NOTE Ergo prefill pipeline needs multiple GPUs and is disabled by tracing" << std::endl;
    Session session{p,model,profile,context,trace.is_open() ? &trace : nullptr,logits_out.is_open() ? &logits_out : nullptr,split_record,
                    draft ? draft_max : 0,prefill_batch,active_pipeline,batch_verify,min_confidence,attention,attention,experts,experts,mxfp8,mxfp8,
                    {},std::vector<float>(size_t(p.vocab))};
    const auto& placement = model.placement();
    std::cout << "INFO engine_kind=ergo kv=f16 drafting=" << (draft ? "dspark" : "off")
              << " dspark=" << int(draft != nullptr) << " experts=" << p.experts
              << " routed_experts=" << p.routed_experts
              << " mxfp8=" << int(p.uses_mxfp8) << " rht256=" << int(p.uses_rht256)
              << " attention_mode=swa+full expert_staged_mib=" << double(placement.cold)/MiB
              << " prefill_batch=" << prefill_batch
              << " expert_profile=" << (profile && profile->loaded() ? "loaded" : "off")
              << " expert_learning=" << int(profile && profile->learning())
              << " expert_residency=" << (profile_residency && profile && profile->loaded() ? "profile" : "balanced")
              << " expert_cache_slots=" << cache_slots << " prefill_cache_slots=" << prefill_cache_slots;
    std::cout << " prefill_attention=" << prefill_attention_name(attention) << " prefill_pipeline=" << active_pipeline
              << " prefill_experts=" << prefill_experts_name(experts) << " prefill_mxfp8=" << prefill_mxfp8_name(mxfp8);
    if (draft) std::cout << " draft_gpu=" << placement.devices.size()-1 << " draft_verify=" << (batch_verify ? "batch" : "serial");
    std::cout << '\n';
    model.memory_report(std::cout);
    std::cout << "READY " << context << " stop" << std::endl;

    using Flag = std::shared_ptr<std::atomic<bool>>;
    struct Command { std::string line; Flag cancel; };
    std::deque<Command> queue;
    std::mutex mutex;
    std::condition_variable cv;
    bool eof = false;
    std::thread input([&]{
        Flag last;
        for (std::string line; std::getline(std::cin,line);) {
            if (line == "STOP") {
                if (last) last->store(true);
                continue;
            }
            const bool quit = line == "QUIT";
            if (quit && last) last->store(true);
            auto flag = std::make_shared<std::atomic<bool>>(false);
            if (line.starts_with("GEN ")) last = flag;
            {
                std::lock_guard lock(mutex);
                queue.push_back({std::move(line),std::move(flag)});
            }
            cv.notify_one();
            if (quit) break;
        }
        { std::lock_guard lock(mutex); eof = true; }
        cv.notify_one();
    });
    for (;;) {
        Command next;
        {
            std::unique_lock lock(mutex);
            cv.wait(lock,[&]{ return eof || !queue.empty(); });
            if (queue.empty()) break;
            next = std::move(queue.front());
            queue.pop_front();
        }
        if (next.line == "QUIT") break;
        if (next.line == "WRAP") { session.history.clear(); std::cout << "OK" << std::endl; continue; }
        try {
            if (!next.line.starts_with("GEN ")) throw std::runtime_error("unsupported Ergo engine command");
            session.run(next.line,*next.cancel);
        } catch (const std::exception& e) {
            session.history.clear();
            std::cout << "ERR " << e.what() << "\nDONE 0 0 0 0 error 0 0 0 0 0" << std::endl;
        }
    }
    input.join();
    return 0;
}
} // namespace ergo
