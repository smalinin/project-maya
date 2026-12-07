#include "ergo_pack.hpp"
#include "ergo_shared_ffn.hpp"
#include "ergo_expert_cache.hpp"
#include "ergo_prefill_attention.hpp"
#include "ergo_prefill_experts.hpp"
#include "ergo_prefill_mxfp8.hpp"

#include <numeric>

namespace ergo {

Placement place(const Pack& p, int ctx, const std::vector<uint64_t>& budgets,
                uint64_t reserve, const std::vector<int>& fixed, int batch, int cache_slots, bool prefill_attention,
                bool grouped_experts, bool grouped_mxfp8) {
    const size_t n = p.layers.size(), g = budgets.size();
    if (ctx <= 0 || ctx > p.max_context) throw std::runtime_error("context outside model limit");
    if (batch < 1 || batch > max_prefill_batch)
        throw std::runtime_error("Ergo batch must be in [1,"+std::to_string(max_prefill_batch)+"]");
    batch = std::min(batch,ctx);
    if (cache_slots < 0 || cache_slots > max_expert_cache_slots)
        throw std::runtime_error("Ergo expert cache must be in [0,128] slots per GPU");
    if (g == 0 || g > n) throw std::runtime_error("need 1..n_layers GPU budgets");
    for (auto b : budgets) if (b <= reserve) throw std::runtime_error("GPU budget does not cover reserve");
    std::vector<uint64_t> weights(n + 1), kv(n + 1), experts(n + 1);
    std::vector<int> global(n + 1), grouped(n + 1);
    for (size_t j = 0; j < n; ++j) {
        weights[j+1] = weights[j] + p.layers[j].fixed_bytes;
        kv[j+1] = kv[j] + p.layer_kv_bytes(j, ctx);
        experts[j+1] = experts[j] + p.layers[j].expert_bytes * uint64_t(p.layers[j].experts);
        global[j+1] = global[j] + int(!p.layers[j].swa);
        grouped[j+1] = grouped[j] + int(grouped_experts && grouped_experts_supported(p.layers[j]));
    }
    const auto remote=SharedFfnConfig::from_env();
    if (remote.gpu>=int(g)) throw std::runtime_error("Ergo shared FFN helper GPU is outside the split");
    const auto helper_bytes=remote.workspace(p);
    if (remote.gpu>=0 && helper_bytes>=budgets[remote.gpu]-reserve)
        throw std::runtime_error("Ergo shared FFN exceeds the helper GPU budget");
    const bool device_routes=grouped_experts && prefill_gpu_router_requested();
    const auto segment = [&](size_t gpu, size_t a, size_t b) {
        DevicePlan v;
        v.begin = a; v.end = b;
        v.shared_ffn=gpu==size_t(remote.gpu) ? helper_bytes : 0;
        v.budget = budgets[gpu] - reserve - v.shared_ffn;
        v.fixed = weights[b] - weights[a];
        if (a == 0) v.fixed += p.embedding->stored_bytes();
        if (b == n) v.fixed += p.output_norm->bytes + p.output->stored_bytes();
        v.kv = kv[b] - kv[a];
        if (b == n) v.kv += uint64_t(tail_state_rows(ctx))*p.embd*sizeof(float);
        for (size_t i = a; i < b; ++i) v.staging = std::max(v.staging, p.layers[i].expert_bytes);
        if (batch > 1) {
            // Activations, routers, per-expert results, and provisional K/V for each layer.
            const uint64_t n = p.embd;
            v.batch = sizeof(float)*batch*(3*n+p.experts+uint64_t(p.top_k)*(n+1)) +
                      2*sizeof(uint16_t)*batch*uint64_t(p.kv_heads)*p.head_dim*(b-a);
            if (grouped[a]!=grouped[b]) {
                v.prefill_expert_rows = std::min(prefill_expert_tile,batch);
                v.batch += prefill_expert_workspace(p,batch,v.prefill_expert_rows);
            }
            if (grouped_mxfp8 && p.uses_mxfp8) {
                for (size_t i=a; i<b; ++i) {
                    const auto& l=p.layers[i];
                    if (grouped_mxfp8_supported(l))
                        v.prefill_mxfp8_ffn=std::max(v.prefill_mxfp8_ffn,int(l.up->info->shape[1]));
                }
            }
            if (grouped_experts) {
                for (size_t i=a; i<b; ++i) {
                    const auto& l=p.layers[i];
                    if (grouped_quant_projections_supported(l))
                        v.prefill_quant_ffn=std::max(v.prefill_quant_ffn,int(l.up->info->shape[1]));
                }
            }
            if (device_routes) {
                for (size_t l=a;l<b;++l) v.prefill_router |= prefill_gpu_layer(p.layers[l],p.top_k);
                if (v.prefill_router) v.batch+=prefill_router_workspace(p,batch);
            }
            const int ffn = std::max(v.prefill_mxfp8_ffn,v.prefill_quant_ffn);
            if (ffn) v.batch += prefill_mxfp8_workspace(p,batch,ffn);
            if (v.prefill_quant_ffn) v.batch += prefill_quant_workspace(p,batch,v.prefill_quant_ffn);
            if (prefill_attention)
                v.batch += sizeof(float)*(2*uint64_t(batch)*p.heads*p.head_dim+
                                           prefill_attention_scores(batch,p.heads,global[a]!=global[b] ? ctx : std::min(ctx,p.window),p.window));
        }
        return v;
    };
    std::vector<size_t> cut(g + 1, n);
    cut[0] = 0;
    if (!fixed.empty()) {
        if (fixed.size() != g) throw std::runtime_error("one split count is required per GPU");
        for (size_t i = 0; i < g; ++i) {
            if (fixed[i] < 1 || size_t(fixed[i]) > n - cut[i]) throw std::runtime_error("invalid layer split");
            cut[i+1] = cut[i] + size_t(fixed[i]);
        }
        if (cut[g] != n) throw std::runtime_error("layer split must sum to the layer count");
    } else {
        const double inf = std::numeric_limits<double>::infinity();
        std::vector<std::vector<double>> score(g + 1, std::vector<double>(n + 1, inf));
        std::vector<std::vector<size_t>> prev(g + 1, std::vector<size_t>(n + 1));
        score[0][0] = 0;
        for (size_t i = 0; i < g; ++i) {
            for (size_t b = i + 1; b <= n - (g - i - 1); ++b) {
                for (size_t a = i; a < b; ++a) {
                    if (remote.owns_requested(i,a,b)) continue;
                    const auto v = segment(i, a, b);
                    const auto minimum = v.fixed + v.kv + v.staging + v.batch;
                    if (minimum > v.budget) continue;
                    const double pressure = double(v.fixed + v.kv + v.batch + experts[b] - experts[a]) / double(v.budget);
                    const double s = std::max(score[i][a], pressure);
                    if (s < score[i+1][b]) {
                        score[i+1][b] = s;
                        prev[i+1][b] = a;
                    }
                }
            }
        }
        if (score[g][n] == inf) throw std::runtime_error("no GPU split fits fixed weights, KV and expert staging");
        for (size_t i = g; i > 0; --i) cut[i-1] = prev[i][cut[i]];
    }

    Placement out;
    out.owner.resize(n);
    out.residents.resize(n);
    out.cold = p.routed_bytes;
    for (size_t i = 0; i < g; ++i) {
        if (remote.owns_requested(i,cut[i],cut[i+1]))
            throw std::runtime_error("Ergo remote shared FFN needs GPU-routed MoE layers on other GPUs");
        auto v = segment(i, cut[i], cut[i+1]);
        if (v.fixed + v.kv + v.staging + v.batch > v.budget)
            throw std::runtime_error("fixed weights, KV and workspace exceed the budget for GPU " + std::to_string(i));
        uint64_t left = v.budget - v.fixed - v.kv - v.staging - v.batch;
        v.cache_slots = fit_expert_cache(left,experts[v.end]-experts[v.begin],v.staging,cache_slots);
        v.expert_cache = v.staging*uint64_t(v.cache_slots);
        left -= v.expert_cache;
        for (size_t j = v.begin; j < v.end; ++j) out.owner[j] = static_cast<int>(i);
        // Distribute resident experts evenly until a measured profile can rank their value.
        for (int pass = 0; pass < p.experts; ++pass) {
            bool added = false;
            for (size_t j = v.begin; j < v.end; ++j) {
                const auto bytes = p.layers[j].expert_bytes;
                if (pass < p.layers[j].experts && bytes <= left) {
                    left -= bytes;
                    v.resident += bytes;
                    out.cold -= bytes;
                    ++out.residents[j];
                    added = true;
                }
            }
            if (!added) break;
        }
        out.devices.push_back(v);
    }
    return out;
}
} // namespace ergo
