#include "ergo_draft.hpp"

#include <cmath>

namespace ergo {
namespace {
int integer(const maya::GgufFile& f, std::string_view key, int low, int high) {
    const auto* v = f.get(std::string(key));
    if (v == nullptr || (v->type != maya::MetaType::U32 && v->type != maya::MetaType::I32 &&
                         v->type != maya::MetaType::U16 && v->type != maya::MetaType::U64) ||
        v->u < uint64_t(low) || v->u > uint64_t(high))
        throw std::runtime_error("invalid Ergo DSpark GGUF field " + std::string(key));
    return static_cast<int>(v->u);
}
float real(const maya::GgufFile& f, std::string_view key) {
    const auto* v = f.get(std::string(key));
    if (v == nullptr || !v->is_num() || !std::isfinite(v->num()) || v->num() <= 0 ||
        v->num() > std::numeric_limits<float>::max())
        throw std::runtime_error("invalid Ergo DSpark GGUF field " + std::string(key));
    return static_cast<float>(v->num());
}
uint64_t mul(uint64_t a, uint64_t b, const std::string& name) {
    if (b && a > UINT64_MAX / b) throw std::runtime_error("overflow sizing " + name);
    return a * b;
}
bool matrix(int type) {
    switch (type) {
        case 0: case 1: case 8: case 10: case 12: case 13: case 14: case 30: return true;
        default: return false;
    }
}
} // namespace

DraftPack::DraftPack(const Pack& target, const std::filesystem::path& f)
    : path(f), file(f.string()) {
    const auto* arch = file.get("general.architecture");
    if (arch == nullptr || arch->s != "dflash")
        throw std::runtime_error("Ergo DSpark requires a dflash GGUF with Markov weights");
    if (const auto* n = file.get("split.count"); n && n->u != 1)
        throw std::runtime_error("the Ergo DSpark GGUF must be a single file");
    embd = integer(file,"dflash.embedding_length",target.embd,target.embd);
    heads = integer(file,"dflash.attention.head_count",1,1024);
    kv_heads = integer(file,"dflash.attention.head_count_kv",1,heads);
    head_dim = integer(file,"dflash.attention.key_length",2,1024);
    if (heads % kv_heads || head_dim % 2 ||
        integer(file,"dflash.attention.value_length",head_dim,head_dim) != head_dim)
        throw std::runtime_error("unsupported Ergo DSpark attention geometry");
    ff = integer(file,"dflash.feed_forward_length",1,1<<20);
    const int nl = integer(file,"dflash.block_count",1,64);
    window = integer(file,"dflash.attention.sliding_window",1,1<<20);
    block = integer(file,"dflash.block_size",2,max_draft_block);
    mask_token = integer(file,"tokenizer.ggml.mask_token_id",0,target.vocab-1);
    vocab = target.vocab;
    rope_base = real(file,"dflash.rope.freq_base");
    epsilon = real(file,"dflash.attention.layer_norm_rms_epsilon");
    const auto* sample = file.get("dflash.sample_from_anchor");
    if (sample && sample->type != maya::MetaType::BOOL)
        throw std::runtime_error("invalid Ergo DSpark sample_from_anchor");
    sample_from_anchor = !sample || sample->u;
    if (const auto* rot = file.get("dflash.rope.dimension_count"); rot && rot->u != uint64_t(head_dim))
        throw std::runtime_error("partial RoPE is not supported by this Ergo DSpark backbone");
    maya::MetaValue layer_ids, swa;
    if (!file.get_full("dflash.target_layers",layer_ids) || layer_ids.type != maya::MetaType::ARRAY ||
        (layer_ids.elem != maya::MetaType::U32 && layer_ids.elem != maya::MetaType::I32) ||
        layer_ids.items.empty() || layer_ids.items.size() > 64)
        throw std::runtime_error("missing Ergo DSpark target layers");
    for (const auto& id : layer_ids.items) {
        if (id.u >= target.layers.size() || std::ranges::find(taps,int(id.u)) != taps.end())
            throw std::runtime_error("out-of-range or duplicate Ergo DSpark target layer");
        taps.push_back(int(id.u));
    }
    if (!file.get_full("dflash.attention.sliding_window_pattern",swa) || swa.type != maya::MetaType::ARRAY ||
        swa.elem != maya::MetaType::BOOL || swa.items.size() != size_t(nl) ||
        !std::ranges::all_of(swa.items,[](const auto& value) { return value.u == 1; }))
        throw std::runtime_error("only all-SWA Ergo DSpark backbones are supported");

    {
        maya::MetaValue tv, dv;
        if (!file.get_full("tokenizer.ggml.tokens",dv) || !target.shards.front()->get_full("tokenizer.ggml.tokens",tv) ||
            dv.type != maya::MetaType::ARRAY || tv.type != maya::MetaType::ARRAY ||
            dv.elem != maya::MetaType::STRING || tv.elem != maya::MetaType::STRING ||
            dv.items.size() != size_t(vocab) || tv.items.size() != size_t(vocab) ||
            !std::ranges::equal(dv.items,tv.items,{},&maya::MetaValue::s,&maya::MetaValue::s) ||
            tv.items[size_t(mask_token)].s != "<mask>")
            throw std::runtime_error("Ergo DSpark vocabulary does not match the target vocabulary");
    }

    const uint64_t data = file.data_start(), size = file.file_size();
    std::vector<std::pair<uint64_t,uint64_t>> ranges;
    for (const auto& ti : file.tensors()) {
        int elems = 0, bytes = 0;
        if (ti.shape.empty() || !maya::block_geometry(ti.type,elems,bytes) ||
            !ti.shape[0] || ti.shape[0] % uint64_t(elems))
            throw std::runtime_error("invalid Ergo DSpark storage for " + ti.name);
        const uint64_t row = mul(ti.shape[0]/uint64_t(elems),uint64_t(bytes),ti.name);
        uint64_t len = row;
        for (size_t i = 1; i < ti.shape.size(); ++i) len = mul(len,ti.shape[i],ti.name);
        if (!len || data > size || ti.offset > size-data || len > size-data-ti.offset)
            throw std::runtime_error("truncated Ergo DSpark tensor " + ti.name);
        if (!tensors.emplace(ti.name,Tensor{&ti,&file,0,row,len}).second)
            throw std::runtime_error("duplicate Ergo DSpark tensor " + ti.name);
        ranges.emplace_back(ti.offset,ti.offset+len);
    }
    std::ranges::sort(ranges);
    for (size_t i = 1; i < ranges.size(); ++i)
        if (ranges[i].first < ranges[i-1].second) throw std::runtime_error("overlapping Ergo DSpark tensors");

    const auto take = [&](std::string_view name, std::initializer_list<uint64_t> dims,
                          bool norm = false, bool optional = false) -> const Tensor* {
        const auto it = tensors.find(name);
        if (it == tensors.end() && optional) return nullptr;
        if (it == tensors.end()) throw std::runtime_error("missing Ergo DSpark tensor " + std::string(name));
        const auto& t = it->second;
        if (!std::ranges::equal(t.info->shape,dims) || (norm ? t.type()!=0 : !matrix(t.type())))
            throw std::runtime_error("unsupported Ergo DSpark tensor " + std::string(name));
        weights_bytes += t.bytes;
        return &t;
    };
    const auto mr = tensors.find("markov_w1.weight");
    if (mr == tensors.end() || mr->second.info->shape.size() != 2 || mr->second.info->shape[0] > 65536)
        throw std::runtime_error("invalid Ergo DSpark Markov rank");
    rank = static_cast<int>(mr->second.info->shape[0]);
    const uint64_t d = embd, q = heads*head_dim, kv = kv_heads*head_dim, v = vocab, r = rank, wide = ff;
    fc = take("fc.weight",{d*taps.size(),d});
    enc_norm = take("enc.output_norm.weight",{d},true);
    out_norm = take("output_norm.weight",{d},true);
    markov_row = take("markov_w1.weight",{r,v});
    markov_head = take("markov_w2.weight",{r,v});
    markov_bias = take("markov_w2.bias",{v},true,true);
    const auto ci = tensors.find("conf_proj.weight");
    if (ci != tensors.end()) {
        if (ci->second.info->shape != std::vector<uint64_t>{d+r} ||
            (ci->second.type()!=0 && ci->second.type()!=1 && ci->second.type()!=30))
            throw std::runtime_error("unsupported Ergo DSpark confidence head");
        confidence = &ci->second;
        weights_bytes += confidence->bytes;
    }
    confidence_bias = take("conf_proj.bias",{1},true,true);
    if (const auto* hc = file.get("dflash.has_confidence_head"); hc && bool(hc->u)!=bool(confidence))
        throw std::runtime_error("Ergo DSpark confidence metadata does not match its tensors");
    for (int i = 0; i < nl; ++i) {
        const auto p = "blk."+std::to_string(i)+".";
        layers.push_back({
            take(p+"attn_norm.weight",{d},true),take(p+"attn_q.weight",{d,q}),
            take(p+"attn_k.weight",{d,kv}),take(p+"attn_v.weight",{d,kv}),
            take(p+"attn_q_norm.weight",{uint64_t(head_dim)},true),take(p+"attn_k_norm.weight",{uint64_t(head_dim)},true),
            take(p+"attn_output.weight",{q,d}),take(p+"ffn_norm.weight",{d},true),
            take(p+"ffn_gate.weight",{d,wide}),take(p+"ffn_up.weight",{d,wide}),take(p+"ffn_down.weight",{wide,d}),
        });
    }
    // Reject extra pathways we do not implement rather than accidentally using the base graph.
    if (weights_bytes != [&] {
            uint64_t sum = 0;
            for (const auto& [name,t] : tensors) sum += t.bytes;
            return sum;
        }())
        throw std::runtime_error("Ergo DSpark GGUF has unsupported extra tensors");
}

uint64_t DraftPack::kv_bytes(int context) const {
    return uint64_t(kv_ring_rows(context, window))*kv_heads*head_dim*layers.size()*(sizeof(uint16_t)+sizeof(float));
}

uint64_t DraftPack::reserve_bytes(int context) const {
    const uint64_t d = embd, q = heads*head_dim, kv = kv_heads*head_dim;
    // Dedicated arena, row scores, both logits, and additional activation quant scratch.
    const auto work = 4*(d*(uint64_t(block)+taps.size()+8) + (q+2*kv)*block +
                     uint64_t(heads)*(capacity(context)+block) + 2*uint64_t(ff) + uint64_t(vocab)*2 + rank+d+rank)
                      + uint64_t(d)*taps.size()*2 + (sizeof(uint16_t)+sizeof(float))*kv*block;
    return weights_bytes+kv_bytes(context)+work+8*MiB;
}

std::vector<uint64_t> budgets_for_draft(std::vector<uint64_t> budgets, const DraftPack* draft, int context) {
    if (!draft) return budgets;
    const auto extra = draft->reserve_bytes(context);
    if (budgets.empty() || budgets.back() <= extra)
        throw std::runtime_error("the last Ergo GPU cannot fit DSpark weights and KV");
    budgets.back() -= extra;
    return budgets;
}

} // namespace ergo
