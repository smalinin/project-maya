#include "ergo_split_tg.hpp"
#include "ergo_expert_cache.hpp"
#include "ergo_profile.hpp"

#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>

namespace ergo {
namespace {
constexpr std::string_view v1 = "maya-ergo-tg-v1", v2 = "maya-ergo-tg-v2";

bool valid_ms(double x) { return std::isfinite(x) && x>=0; }

double compute_ms(const TgSplitLayer& l) {
    return (l.qkv+l.kv+l.attention_out+l.dense+l.experts)/l.samples;
}

int layer_class(const Layer& l) {
    return 2*int(l.swa)+int(bool(l.router));
}

std::vector<uint64_t> replay(const Pack& p, const ExpertProfile* profile, const TgSplitTrace& data,
                             const Placement& placement, int pp_slots) {
    std::vector<uint8_t> resident(p.layers.size()*size_t(p.experts),0);
    for (size_t l=0; l<p.layers.size(); ++l) {
        std::vector<int> ids;
        if (profile && profile->loaded()) ids=profile->ranked(l,placement.residents[l]);
        else {
            ids.resize(size_t(placement.residents[l]));
            std::iota(ids.begin(),ids.end(),0);
        }
        for (const int e : ids) resident[l*size_t(p.experts)+size_t(e)]=1;
    }

    std::vector<uint64_t> bytes(placement.devices.size());
    for (size_t g=0; g<placement.devices.size(); ++g) {
        const auto& d=placement.devices[g];
        const int slots=d.cache_slots-prefill_cache_share(d.cache_slots,pp_slots);
        ExpertCache cache(size_t(slots),(d.end-d.begin)*size_t(p.experts));
        // Warm the same trace once before counting. For ordinary decode the
        // per-device LRU is untouched by prefill, so this models repeat runs.
        for (int pass=0; pass<2; ++pass) for (size_t t=0; t<data.steps; ++t)
            for (size_t l=d.begin; l<d.end; ++l) {
                if (!p.layers[l].router) continue;
                for (int k=0;k<p.top_k;++k) {
                    const size_t e=size_t(data.routes[(t*p.layers.size()+l)*size_t(p.top_k)+size_t(k)]);
                    if (resident[l*size_t(p.experts)+e]) continue;
                    const size_t key=(l-d.begin)*size_t(p.experts)+e;
                    if (cache.find(key)!=ExpertCache::miss) continue;
                    if (pass) bytes[g]+=p.layers[l].expert_bytes;
                    const auto slot=cache.reserve();
                    if (slot!=ExpertCache::miss) cache.publish(slot,key);
                }
            }
    }
    return bytes;
}

struct Cost {
    double compute{}, h2d{};
    uint64_t bytes{};
    double total() const { return compute+h2d; }
};

Cost estimate(const Pack& p, const ExpertProfile* profile, const TgSplitTrace& data,
              const Placement& candidate, int pp_slots) {
    struct Mean { double sum{}; unsigned n{}; };
    std::vector<std::array<Mean,4>> speed(data.edge_ms.size());
    std::vector<double> copy_ms(speed.size()), copy_bytes(speed.size());
    for (size_t l=0; l<data.layers.size(); ++l) {
        const auto& measured=data.layers[l];
        auto& m=speed[measured.gpu][size_t(layer_class(p.layers[l]))];
        m.sum+=compute_ms(measured);
        ++m.n;
        copy_ms[measured.gpu]+=measured.h2d;
        copy_bytes[measured.gpu]+=double(measured.h2d_bytes);
    }
    const double all_bytes=std::accumulate(copy_bytes.begin(),copy_bytes.end(),0.);
    const double fallback=all_bytes>0 ? std::accumulate(copy_ms.begin(),copy_ms.end(),0.)/all_bytes : 0.;
    Cost cost;
    cost.compute=std::accumulate(data.edge_ms.begin(),data.edge_ms.end(),0.);
    for (size_t l=0; l<data.layers.size(); ++l) {
        const auto& m=data.layers[l];
        const size_t group=size_t(layer_class(p.layers[l])), to=size_t(candidate.owner[l]);
        const auto& a=speed[m.gpu][group];
        const auto& b=speed[to][group];
        const double ratio=to!=m.gpu && a.sum>0 && b.n && b.sum>0 ?
            (b.sum/b.n)/(a.sum/a.n) : 1.;
        cost.compute+=ratio*compute_ms(m)+m.routing/m.samples;
    }
    const auto bytes=replay(p,profile,data,candidate,pp_slots);
    for (size_t g=0; g<bytes.size(); ++g) {
        const double rate=copy_bytes[g]>0 ? copy_ms[g]/copy_bytes[g] : fallback;
        if (bytes[g] && rate<=0) cost.h2d=std::numeric_limits<double>::infinity();
        else cost.h2d+=double(bytes[g])*rate/double(data.steps);
        cost.bytes+=bytes[g];
    }
    return cost;
}

void print_split(std::ostream& out, const std::vector<int>& split) {
    for (size_t i=0;i<split.size();++i) out << (i ? "," : "") << split[i];
}
} // namespace

void TgSplitTrace::write(std::ostream& out, const Pack& p) const {
    out << (device_keys.empty() ? v1 : v2) << ' ' << expert_model_fingerprint(p) << ' ' << context << ' ' << edge_ms.size()
        << ' ' << layers.size() << ' ' << p.top_k << ' ' << steps << '\n' << std::setprecision(9);
    if (!device_keys.empty()) {
        for (const auto& key : device_keys) out << key << ' ';
        out << '\n';
    }
    // All layers of a given CUDA device were sampled at the same steps.
    std::vector<unsigned> samples(edge_ms.size());
    for (const auto& m : layers) samples[m.gpu]=m.samples;
    for (size_t i=0;i<edge_ms.size();++i) out << edge_ms[i]/std::max(1u,samples[i]) << ' ';
    out << '\n';
    for (const auto& m : layers)
        out << m.gpu << ' ' << m.samples << ' ' << m.h2d_bytes << ' ' << m.qkv << ' ' << m.kv << ' '
            << m.attention_out << ' ' << m.dense << ' ' << m.routing << ' ' << m.experts << ' ' << m.h2d << '\n';
    const size_t stride=layers.size()*size_t(p.top_k);
    for (size_t t=0;t<steps;++t) {
        for (size_t i=0;i<stride;++i) out << routes[t*stride+i] << ' ';
        out << '\n';
    }
}

TgSplitTrace TgSplitTrace::read(const std::filesystem::path& path, const Pack& p, int context, size_t devices) {
    const auto bad=[&](std::string_view why) { throw std::runtime_error(path.string()+": "+std::string(why)); };
    if (!std::filesystem::is_regular_file(path) || std::filesystem::file_size(path)>16*MiB)
        bad("expected a bounded Ergo TG split trace");
    std::ifstream in(path);
    std::string tag;
    uint64_t model=0;
    size_t g=0,n=0,k=0;
    TgSplitTrace r;
    if (!(in >> tag >> model >> r.context >> g >> n >> k >> r.steps) || (tag!=v1 && tag!=v2) ||
        r.context!=context || g!=devices || !g || n!=p.layers.size() || k!=size_t(p.top_k) ||
        !r.steps || r.steps>256 || model!=expert_model_fingerprint(p))
        bad("TG split trace does not match model, context or device count");
    if (tag==v2) {
        r.device_keys.resize(g);
        for (auto& key : r.device_keys) if (!(in >> key) || key.size()>64) bad("invalid CUDA device key");
    }
    r.edge_ms.resize(g);
    for (auto& ms : r.edge_ms) if (!(in >> ms) || !valid_ms(ms)) bad("invalid edge timing");
    r.layers.resize(n);
    for (auto& m : r.layers) {
        if (!(in >> m.gpu >> m.samples >> m.h2d_bytes >> m.qkv >> m.kv >> m.attention_out >>
              m.dense >> m.routing >> m.experts >> m.h2d) || m.gpu>=g || !m.samples || m.samples>r.steps ||
              !valid_ms(m.qkv) || !valid_ms(m.kv) || !valid_ms(m.attention_out) || !valid_ms(m.dense) ||
              !valid_ms(m.routing) || !valid_ms(m.experts) || !valid_ms(m.h2d))
            bad("invalid layer timing");
    }
    r.routes.resize(r.steps*n*k);
    for (size_t t=0;t<r.steps;++t) for (size_t l=0;l<n;++l) for (size_t e=0;e<k;++e) {
        auto& id=r.routes[(t*n+l)*k+e];
        if (!(in >> id) || (p.layers[l].router ? id<0 || id>=p.layers[l].experts : id!=-1))
            bad("invalid routed expert index");
    }
    if (in >> tag) bad("unexpected data after routes");
    return r;
}

std::vector<int> report_tg_splits(std::ostream& out, const Pack& p, const ExpertProfile* profile,
                                 const TgSplitTrace& data, const Placement& base, int pp_slots,
                                 const std::function<Placement(const std::vector<int>&)>& plan) {
    std::vector<int> split;
    for (const auto& d : base.devices) split.push_back(int(d.end-d.begin));
    auto best=split;
    Cost best_cost=estimate(p,profile,data,base,pp_slots);
    out << "Ergo TG advice (repeat replay, same CUDA device order, " << data.steps << " recorded tokens)\n";
    const auto show=[&](std::string_view label,const std::vector<int>& v,const Cost& c) {
        out << "TG split " << label << ' ';
        print_split(out,v);
        out << std::setprecision(3) << " ms/tok=" << c.total() << " compute=" << c.compute << " h2d=" << c.h2d
            << " replay_MiB/tok=" << double(c.bytes)/MiB/double(data.steps) << '\n';
    };
    show("baseline",split,best_cost);
    for (size_t i=0; i+1<split.size(); ++i) for (int step : {-1,1}) {
        auto v=split;
        v[i]+=step; v[i+1]-=step;
        if (v[i]<1 || v[i+1]<1) continue;
        Placement candidate;
        try { candidate=plan(v); } catch (const std::runtime_error&) { continue; }
        const auto c=estimate(p,profile,data,candidate,pp_slots);
        show("candidate",v,c);
        if (c.total()<best_cost.total()) { best=v; best_cost=c; }
    }
    show("best",best,best_cost);
    return best;
}
} // namespace ergo
