#include "ergo_profile.hpp"

#include <bit>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <map>
#include <numeric>
#include <random>
#include <tuple>

namespace ergo {
namespace {
constexpr std::string_view magic = "maya-ergo-experts-v1";
constexpr uint64_t max_counter = (uint64_t{1}<<60)-1;
} // namespace

// Match the model independently of the link path, GPU split, and GGUF
// part names. Hash tensor descriptors and bounded weight samples rather
// than pre-reading hundreds of GiB during every preflight.
uint64_t expert_model_fingerprint(const Pack& p) {
    uint64_t h = 14695981039346656037ull;
    const auto push = [&](uint8_t b) { h = (h^b)*1099511628211ull; };
    const auto number = [&](uint64_t x) {
        for (int i = 0; i < 8; ++i) push(uint8_t(x>>(8*i)));
    };
    number(p.layers.size()); number(p.experts); number(p.top_k); number(p.window);
    number(p.expert_normalize); number(std::bit_cast<uint32_t>(p.expert_scale));
    number(std::bit_cast<uint32_t>(p.epsilon)); number(std::bit_cast<uint32_t>(p.rope_base));
    for (const auto& layer : p.layers) number(layer.swa);
    for (const auto& [name,t] : p.tensors) {
        number(name.size());
        for (unsigned char c : name) push(c);
        number(t.type()); number(t.bytes); number(t.info->shape.size());
        for (auto dim : t.info->shape) number(dim);
        const auto* data = t.data();
        const uint64_t n = std::min<uint64_t>(t.bytes,64), tail = t.bytes-n;
        for (const auto off : {uint64_t(0),tail/2,tail})
            for (uint64_t i = 0; i < n; ++i) push(data[off+i]);
    }
    return h;
}
ExpertProfile::ExpertProfile(const Pack& p, const std::filesystem::path& in, const std::filesystem::path& out)
    : pack_(p), stamp_(expert_model_fingerprint(p)), output_(out),
      prefill_(p.layers.size()*p.experts), decode_(prefill_.size()) {
    const auto read = [&](const std::filesystem::path& path) {
        const auto bad = [&](std::string_view reason) {
            return std::runtime_error("Ergo expert profile " + std::string(reason) + ": " + path.string());
        };
        if (!std::filesystem::is_regular_file(path)) throw bad("is not a readable file");
        if (std::filesystem::file_size(path) > 40*prefill_.size()+128) throw bad("is too large");
        std::ifstream f(path);
        std::string version;
        uint64_t saved = 0, layers = 0, experts = 0;
        if (!(f >> version >> std::hex >> saved >> std::dec >> layers >> experts) || version != magic)
            throw bad("has an invalid header");
        if (saved != stamp_ || layers != p.layers.size() || experts != uint64_t(p.experts))
            throw bad("belongs to another model");
        for (auto* values : {&prefill_, &decode_}) for (auto& v : *values)
            if (!(f >> v) || v > max_counter) throw bad("has invalid or missing counters");
        f >> std::ws;
        if (!f.eof() || f.bad()) throw bad("has trailing data");
        loaded_ = true;
    };
    // Validate any existing output too: never replace an unrelated file. If an
    // explicit input differs from it, that input seeds the next saved profile.
    if (!out.empty() && std::filesystem::exists(out)) read(out);
    if (!in.empty() && in != out) read(in);
}

std::vector<int> ExpertProfile::ranked(size_t layer, int slots) const {
    const size_t at = layer*pack_.experts;
    const int count = pack_.layers.at(layer).experts;
    if (slots < 0 || slots > count) throw std::logic_error("Ergo resident slots exceed the layer expert count");
    std::vector<int> ids(static_cast<size_t>(count));
    std::iota(ids.begin(),ids.end(),0);
    if (slots) std::partial_sort(ids.begin(),ids.begin()+slots,ids.end(),[&](int a, int b) {
        return std::tuple(decode_[at+a],prefill_[at+a],-a) > std::tuple(decode_[at+b],prefill_[at+b],-b);
    });
    ids.resize(size_t(slots));
    return ids;
}

void ExpertProfile::redistribute(Placement& placement) const {
    if (!loaded_) return;
    struct Candidate { size_t layer, key; bool was_resident; };
    for (const auto& device : placement.devices) {
        // Never trade a large weight for a small one (or vice versa). Each
        // pool keeps the same bytes and count, even with mixed expert types.
        std::map<uint64_t,std::vector<size_t>> pools;
        for (size_t l=device.begin; l<device.end; ++l)
            if (const auto bytes=pack_.layers[l].expert_bytes; bytes)
                pools[bytes].push_back(l);
        for (const auto& [bytes,layers] : pools) {
            if (layers.size()<2) continue;
            size_t slots = 0, available = 0;
            for (const size_t l : layers) {
                slots += size_t(placement.residents[l]);
                available += size_t(pack_.layers[l].experts);
            }
            if (slots==0 || slots==available) continue;
            std::vector<Candidate> candidates;
            candidates.reserve(available);
            for (const size_t l : layers) {
                const int count = pack_.layers[l].experts;
                const auto ids = ranked(l,count);
                for (int j=0; j<count; ++j)
                    candidates.push_back({l,l*size_t(pack_.experts)+size_t(ids[j]),j<placement.residents[l]});
                placement.residents[l] = 0;
            }
            const auto prefer = [&](const Candidate& a, const Candidate& b) {
                const auto score = [&](const Candidate& c) {
                    return std::tuple(decode_[c.key],prefill_[c.key],c.was_resident);
                };
                return score(a)!=score(b) ? score(a)>score(b) : a.key<b.key;
            };
            const auto end = candidates.begin()+std::ptrdiff_t(slots);
            std::partial_sort(candidates.begin(),end,candidates.end(),prefer);
            for (auto it=candidates.begin(); it!=end; ++it) ++placement.residents[it->layer];
        }
    }
}

void ExpertProfile::report_redistribution(std::ostream& out, const Placement& placement,
                                         std::span<const int> before) const {
    for (size_t i=0; i<placement.devices.size(); ++i) {
        const auto& d = placement.devices[i];
        long double tg[2]{}, pp[2]{};
        int moved = 0;
        for (size_t l=d.begin; l<d.end; ++l) {
            if (!pack_.layers[l].expert_bytes) continue;
            const int count = pack_.layers[l].experts;
            const auto ids = ranked(l,count);
            const int a = before[l], b = placement.residents[l];
            moved += std::max(0,b-a);
            for (int j=std::min(a,b); j<count; ++j) {
                const size_t key = l*size_t(pack_.experts)+size_t(ids[j]);
                if (j>=a) { tg[0] += decode_[key]; pp[0] += prefill_[key]; }
                if (j>=b) { tg[1] += decode_[key]; pp[1] += prefill_[key]; }
            }
        }
        out << "Ergo residency GPU " << i << " moved_slots=" << moved
            << " decode_nonresident=" << tg[0] << "->" << tg[1]
            << " prefill_nonresident=" << pp[0] << "->" << pp[1] << '\n';
    }
}

void ExpertProfile::observe(size_t layer, std::span<const int> ids, bool decode) {
    auto& counts = decode ? decode_ : prefill_;
    for (int id : ids) {
        auto& value = counts[layer*pack_.experts+id];
        if (value < max_counter) ++value;
    }
    // A prefill pipeline owns disjoint layers on its workers. Only the dirty flag is shared.
    dirty_.store(true,std::memory_order_relaxed);
}

void ExpertProfile::save() {
    if (!learning() || !dirty_.load(std::memory_order_relaxed)) return;
    std::filesystem::path tmp = output_;
    tmp += ".tmp-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
           "-" + std::to_string(std::random_device{}());
    try {
        std::ofstream f(tmp,std::ios::trunc);
        if (!f) throw std::runtime_error("cannot write " + tmp.string());
        f << magic << ' ' << std::hex << stamp_ << std::dec << ' ' << pack_.layers.size() << ' ' << pack_.experts << '\n';
        for (const auto* values : {&prefill_, &decode_}) {
            for (size_t i = 0; i < values->size(); ++i)
                f << (*values)[i] << ((i+1)%pack_.experts ? ' ' : '\n');
        }
        f.close();
        if (!f) throw std::runtime_error("cannot complete " + tmp.string());
        std::filesystem::rename(tmp,output_);
        dirty_.store(false,std::memory_order_relaxed);
    } catch (...) {
        std::error_code ec;
        std::filesystem::remove(tmp,ec);
        throw;
    }
}

void ExpertProfile::report(std::ostream& out, const Placement& placement) const {
    for (const auto& entry : {std::pair{"prefill", &prefill_},std::pair{"decode", &decode_}}) {
        const auto& v = *entry.second;
        long double total = 0, before = 0, after = 0;
        for (size_t layer = 0; layer < pack_.layers.size(); ++layer) {
            const size_t at = layer*pack_.experts;
            const int slots = placement.residents[layer];
            for (int e = 0; e < pack_.layers[layer].experts; ++e) {
                total += v[at+e];
                if (e < slots) before += v[at+e];
            }
            for (int e : ranked(layer,slots)) after += v[at+e];
        }
        if (total) out << "Ergo expert profile " << entry.first << " replay: "
                       << double(100*before/total) << "% baseline, " << double(100*after/total) << "% ranked\n";
    }
}

} // namespace ergo
