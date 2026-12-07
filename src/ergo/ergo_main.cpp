#include "ergo_draft.hpp"
#include "ergo_expert_cache.hpp"
#include "ergo_prefill_attention.hpp"
#include "ergo_prefill_experts.hpp"
#include "ergo_prefill_mxfp8.hpp"
#include "ergo_profile.hpp"
#include "ergo_shared_ffn.hpp"
#include "ergo_split_tg.hpp"

#include <charconv>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace ergo {
#ifdef MAYA_ERGO_CUDA
int serve(const Pack&, int context, uint64_t reserve, const std::vector<int>& split, std::string_view trace, std::string_view logits_out,
          const DraftPack* draft, int draft_max, float min_confidence, int prefill_batch, bool batch_verify,
          ExpertProfile* profile, int cache_slots, int prefill_cache_slots, PrefillAttention attention, int pipeline,
          PrefillExperts experts, PrefillMxfp8 mxfp8, bool profile_residency, const std::filesystem::path& split_record);
std::vector<uint64_t> cuda_budgets();
std::vector<std::string> tg_split_device_keys();
#endif
namespace {
uint64_t integer(std::string_view s) {
    uint64_t value = 0;
    const auto [end, error] = std::from_chars(s.data(), s.data() + s.size(), value);
    if (error != std::errc{} || end != s.data() + s.size()) throw std::runtime_error("invalid integer: " + std::string(s));
    return value;
}
int int_option(std::string_view s) {
    const auto n = integer(s);
    if (n > uint64_t(INT32_MAX)) throw std::runtime_error("integer out of range: " + std::string(s));
    return static_cast<int>(n);
}
uint64_t mib(std::string_view s) {
    const auto n = integer(s);
    if (n > UINT64_MAX / MiB) throw std::runtime_error("memory quantity too large");
    return n * MiB;
}
template <class F>
auto csv(std::string_view s, F f) {
    std::vector<decltype(f(s))> out;
    while (true) {
        const auto sep = s.find(',');
        out.push_back(f(s.substr(0, sep)));
        if (sep == s.npos) return out;
        s.remove_prefix(sep + 1);
    }
}
} // namespace
} // namespace ergo

int main(int argc, char** argv) {
    using namespace ergo;
    try {
        bool check = false, plan = false, server = false;
        int context = 8192;
        uint64_t reserve = 1024 * MiB;
        std::filesystem::path model, drafter, profile_in, profile_out, basis;
        std::filesystem::path split_record, split_profile;
        int draft_max = 3, prefill_batch = 1, cache_slots = 0, prefill_cache_slots = 0, pipeline = 1;
        PrefillAttention attention=PrefillAttention::reference;
        PrefillExperts experts=PrefillExperts::reference;
        PrefillMxfp8 mxfp8=PrefillMxfp8::reference;
        bool batch_verify = false, profile_residency = false;
        float min_confidence = 0.f;
        std::vector<uint64_t> budgets;
        std::vector<int> split;
        std::string trace, logits_out;
        for (int i = 1; i < argc; ++i) {
            const std::string_view a = argv[i];
            const auto arg = [&]() -> std::string_view {
                if (++i == argc) throw std::runtime_error("missing value for " + std::string(a));
                return argv[i];
            };
            if (a == "--help" || a == "-h") {
                std::cout << "maya-ergo --gguf <first.gguf> [--check | --plan | --serve]\n"
                             "  --max-context <tokens>            F16 KV capacity (default 8192)\n"
                             "  --gpu-budget-mib <list>           free MiB per device for offline --plan\n"
                             "  --reserve-mib <MiB>               per-GPU workspace/driver reserve (default 1024)\n"
                             "  --layer-split <auto|list>         contiguous layer counts\n"
                             "  --prefill-batch <1.." << max_prefill_batch
                          << ">          group expert uploads across prompt tokens (default 1)\n"
                             "  --prefill-attention <reference|global-batched|batched|tiled>  prompt attention (default reference)\n"
                             "  --prefill-pipeline <1..8>        overlap prompt microbatches on multiple GPUs (default 1)\n"
                             "  --prefill-experts <reference|grouped>    IQ2_S and IQ2_XXS multi-token experts (default reference)\n"
                             "  --prefill-mxfp8 <reference|grouped>   reuse MXFP8 weights across prompt rows (default reference)\n"
                             "  --rht-basis <file>                verified sign basis for Magnitude RHT256\n"
                             "  --expert-profile <file>          preload experts from a saved profile\n"
                             "  --expert-profile-save <file>     resume and save expert counts after each request\n"
                             "  --expert-residency <balanced|profile>   allocate resident slots across layers (default balanced)\n"
                             "  --tg-split-record <file>        record layer timings and routes on ordinary decode (--serve)\n"
                             "  --tg-split-profile <file>       advise --plan or steer an automatic --serve split\n"
                             "  --expert-cache-slots <0..128>    total dynamic slots per GPU from the existing weight budget\n"
                             "  --prefill-expert-cache-slots N  reserve N of those slots for prefill (default 0)\n"
                             "  --trace <path>                    write per-token diagnostics in serve mode\n"
                             "  --logits-out <path>               write a float32 logits row per successful request\n"
                             "  --dspark <path>                   optional Ergo DSpark GGUF (default off)\n"
                             "  --draft-verify <serial|batch>      target verification mode (default serial)\n"
                             "  --draft-max <tokens>              size of proposal block (default 3)\n"
                             "  --draft-min-confidence <p>        truncate proposals below p (default 0)\n";
                return 0;
            }
            if (a == "--gguf") model = arg();
            else if (a == "--check") check = true;
            else if (a == "--plan") plan = true;
            else if (a == "--serve") server = true;
            else if (a == "--max-context") context = int_option(arg());
            else if (a == "--gpu-budget-mib") budgets = csv(arg(), mib);
            else if (a == "--reserve-mib") reserve = mib(arg());
            else if (a == "--trace") trace = arg();
            else if (a == "--logits-out") logits_out = arg();
            else if (a == "--prefill-batch") prefill_batch = int_option(arg());
            else if (a == "--prefill-attention") attention = parse_prefill_attention(arg());
            else if (a == "--prefill-pipeline") pipeline = int_option(arg());
            else if (a == "--prefill-experts") experts = parse_prefill_experts(arg());
            else if (a == "--prefill-mxfp8") mxfp8 = parse_prefill_mxfp8(arg());
            else if (a == "--rht-basis") basis = arg();
            else if (a == "--expert-profile") profile_in = arg();
            else if (a == "--expert-profile-save") profile_out = arg();
            else if (a == "--tg-split-record") split_record = arg();
            else if (a == "--tg-split-profile") split_profile = arg();
            else if (a == "--expert-residency") {
                const auto mode = arg();
                if (mode!="balanced" && mode!="profile")
                    throw std::runtime_error("--expert-residency needs balanced or profile");
                profile_residency = mode=="profile";
            }
            else if (a == "--expert-cache-slots") cache_slots = int_option(arg());
            else if (a == "--prefill-expert-cache-slots") prefill_cache_slots = int_option(arg());
            else if (a == "--dspark") drafter = arg();
            else if (a == "--draft-verify") {
                const auto mode = arg();
                if (mode != "serial" && mode != "batch") throw std::runtime_error("--draft-verify needs serial or batch");
                batch_verify = mode == "batch";
            }
            else if (a == "--draft-max") draft_max = int_option(arg());
            else if (a == "--draft-min-confidence") {
                const auto input = arg();
                const auto [end,error] = std::from_chars(input.data(),input.data()+input.size(),min_confidence);
                if (error != std::errc{} || end != input.data()+input.size() ||
                    !std::isfinite(min_confidence) || min_confidence < 0.f || min_confidence > 1.f)
                    throw std::runtime_error("--draft-min-confidence must be in [0,1]");
            }
            else if (a == "--layer-split") { auto v = arg(); if (v != "auto") split = csv(v, int_option); }
            else throw std::runtime_error("unknown option: " + std::string(a));
        }
        if (model.empty() || (int(check) + int(plan) + int(server)) > 1)
            throw std::runtime_error("pass --gguf <first.gguf> and at most one mode (see --help)");
        if (!server && (!trace.empty() || !logits_out.empty()))
            throw std::runtime_error("--trace and --logits-out require --serve");
        if (server && !budgets.empty()) throw std::runtime_error("--gpu-budget-mib is only for offline planning");
        if (!split_profile.empty() && ((!plan && !server) || (plan && !drafter.empty())))
            throw std::runtime_error("--tg-split-profile needs --plan without DSpark or --serve");
        if (!split_record.empty() && (!server || !drafter.empty() || !trace.empty() || split_record==profile_out))
            throw std::runtime_error("--tg-split-record needs --serve without DSpark or --trace, and its own output file");
        if (prefill_batch < 1 || prefill_batch > max_prefill_batch)
            throw std::runtime_error("--prefill-batch must be in [1,"+std::to_string(max_prefill_batch)+"]");
        if (pipeline<1 || pipeline>8) throw std::runtime_error("--prefill-pipeline must be in [1,8]");
        if (pipeline>1 && prefill_batch<2)
            throw std::runtime_error("--prefill-pipeline >1 requires --prefill-batch of at least 2");
        if (experts==PrefillExperts::grouped && prefill_batch<2)
            throw std::runtime_error("--prefill-experts grouped requires --prefill-batch of at least 2");
        if (cache_slots > max_expert_cache_slots) throw std::runtime_error("--expert-cache-slots must be in [0,128]");
        if (prefill_cache_slots > cache_slots)
            throw std::runtime_error("--prefill-expert-cache-slots must not exceed --expert-cache-slots");
        if (prefill_cache_slots && prefill_batch < 2)
            throw std::runtime_error("--prefill-expert-cache-slots requires --prefill-batch of at least 2");
        if (mxfp8==PrefillMxfp8::grouped && prefill_batch<2)
            throw std::runtime_error("--prefill-mxfp8 grouped requires --prefill-batch of at least 2");
        Pack p(model,basis);
        if (attention!=PrefillAttention::reference && (prefill_batch<2 || p.head_dim!=prefill_attention_head_dim))
            throw std::runtime_error("batched --prefill-attention needs a prompt batch of at least two and 128-wide heads");
        if (profile_residency && profile_in.empty() && profile_out.empty())
            throw std::runtime_error("--expert-residency profile needs --expert-profile or --expert-profile-save");
        auto profile = (profile_in.empty() && profile_out.empty()) ? nullptr :
            std::make_unique<ExpertProfile>(p,profile_in,profile_out);
        const auto draft = drafter.empty() ? nullptr : std::make_unique<DraftPack>(p,drafter);
        batch_verify = batch_verify && bool(draft);
        if (draft && (draft_max < 1 || draft_max > draft->max_draft()))
            throw std::runtime_error("--draft-max outside the Ergo DSpark GGUF block");
        const auto compile_plan=[&](const std::vector<int>& cuts) {
            return place(p,context,budgets_for_draft(budgets,draft.get(),context),reserve,cuts,
                         std::max(prefill_batch,batch_verify ? draft_max+1 : 1),cache_slots,
                         attention!=PrefillAttention::reference,experts==PrefillExperts::grouped,
                         mxfp8==PrefillMxfp8::grouped);
        };
        const auto remote=SharedFfnConfig::from_env();
        const auto tuned_plan=[&](const std::vector<int>& cuts) {
            auto candidate=compile_plan(cuts);
            if (profile_residency) profile->redistribute(candidate);
            remote.validate_routes(p,candidate,prefill_cache_slots,bool(draft));
            return candidate;
        };
        if (server) {
#ifdef MAYA_ERGO_CUDA
            if (!split_profile.empty() && split.empty() && !draft) {
                try {
                    budgets=cuda_budgets();
                    const auto data=TgSplitTrace::read(split_profile,p,context,budgets.size());
                    if (data.device_keys.empty() || data.device_keys!=tg_split_device_keys())
                        throw std::runtime_error("CUDA device order or PCIe slots differ from the calibration (or trace is v1)");
                    std::ostringstream advice;
                    split=report_tg_splits(advice,p,profile.get(),data,tuned_plan({}),prefill_cache_slots,tuned_plan);
                    std::cout << "NOTE Ergo TG auto split=";
                    for (size_t g=0;g<split.size();++g) std::cout << (g ? "," : "") << split[g];
                    std::cout << " (saved calibration)\n";
                } catch (const std::exception& e) {
                    std::cout << "NOTE Ergo TG calibration skipped, using the memory split: " << e.what() << '\n';
                }
            }
            return serve(p,context,reserve,split,trace,logits_out,draft.get(),draft_max,min_confidence,prefill_batch,
                         batch_verify,profile.get(),cache_slots,prefill_cache_slots,attention,pipeline,experts,mxfp8,
                         profile_residency,split_record);
#else
            throw std::runtime_error("serve requires the CUDA build of maya-ergo");
#endif
        }
        if (plan) {
#ifdef MAYA_ERGO_CUDA
            if (budgets.empty()) budgets = cuda_budgets();
#endif
            auto fit = compile_plan(split);
            std::vector<int> balanced;
            if (profile_residency && profile->loaded()) {
                balanced = fit.residents;
                profile->redistribute(fit);
            }
            remote.validate_routes(p,fit,prefill_cache_slots,bool(draft));
            std::cout << std::fixed << std::setprecision(1);
            for (size_t i = 0; i < fit.devices.size(); ++i) {
                const auto& d = fit.devices[i];
                const int pp_slots = prefill_cache_share(d.cache_slots,prefill_cache_slots);
                const auto mb = [](uint64_t b) { return double(b) / MiB; };
                std::cout << "GPU " << i << " layers " << d.begin << "-" << d.end - 1
                          << " fixed=" << mb(d.fixed) << " KV=" << mb(d.kv) << " staging=" << mb(d.staging)
                          << " batch=" << mb(d.batch)
                          << " expert_group_rows=" << d.prefill_expert_rows
                          << " mxfp8_ffn=" << d.prefill_mxfp8_ffn
                          << " quant_ffn=" << d.prefill_quant_ffn
                          << " shared_ffn=" << mb(d.shared_ffn) << " resident=" << mb(d.resident) << " expert_cache=" << mb(d.expert_cache)
                          << " cache_slots=" << d.cache_slots << " prefill_slots=" << pp_slots
                          << " decode_slots=" << d.cache_slots-pp_slots << " budget=" << mb(d.budget) << " MiB\n";
            }
            if (draft)
                std::cout << "DSpark GPU " << fit.devices.size()-1 << ": "
                          << double(draft->weights_bytes)/GiB << " GiB weights, "
                          << double(draft->kv_bytes(context))/MiB << " MiB KV, "
                          << double(draft->reserve_bytes(context))/GiB << " GiB reserved total\n";
            std::cout << "non-resident routed weights=" << double(fit.cold) / GiB << " GiB\n";
            if (profile && profile->loaded()) profile->report(std::cout,fit);
            if (!balanced.empty()) profile->report_redistribution(std::cout,fit,balanced);
            if (!split_profile.empty()) {
                const auto data=TgSplitTrace::read(split_profile,p,context,fit.devices.size());
                report_tg_splits(std::cout,p,profile.get(),data,fit,prefill_cache_slots,tuned_plan);
            }
            return 0;
        }
        std::cout << std::fixed << std::setprecision(3) << "Ergo GGUF OK: " << p.paths.size() << " shards, "
                  << p.tensors.size() << " tensors, " << p.layers.size() << " layers ("
                  << std::ranges::count(p.layers, true, &Layer::swa) << " SWA), "
                  << p.vocab << " tokens, " << p.routed_experts << " routed experts, " << double(p.bytes) / GiB << " GiB ("
                  << double(p.routed_bytes) / GiB << " GiB routed)"
                  << (p.uses_mxfp8 ? ", Magnitude MXFP8" : "") << (p.uses_rht256 ? " + RHT256" : "") << '\n';
        if (draft)
            std::cout << "Ergo DSpark GGUF OK: " << draft->layers.size() << " layers, "
                      << draft->taps.size() << " target features, block " << draft->block
                      << ", SWA " << draft->window << ", " << double(draft->weights_bytes)/GiB << " GiB\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "maya-ergo: " << e.what() << '\n';
        return 1;
    }
}
