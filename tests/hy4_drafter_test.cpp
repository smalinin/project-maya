// Host-only GGUF fixtures: explicit DFly2 replacement, validation and legacy fallback.
#include "../src/hy4/hy4_pack.hpp"
#include "../src/hy4_full/hy4_pack.hpp"
#include <chrono>
#include <iostream>
#include <iterator>

namespace fs = std::filesystem;
using Bytes = std::vector<uint8_t>;
static void require(bool ok, const std::string& msg) { if (!ok) throw std::runtime_error(msg); }
template<class T> void put(Bytes& b, T n) {
    for (size_t i = 0; i < sizeof(T); ++i) b.push_back(uint8_t(uint64_t(n) >> (8 * i)));
}
static void str(Bytes& b, const std::string& s) { put<uint64_t>(b, s.size()); b.insert(b.end(), s.begin(), s.end()); }
static void write(const fs::path& p, const Bytes& b) {
    std::ofstream f(p, std::ios::binary); f.write((const char*)b.data(), b.size()); require(bool(f), "write fixture");
}
static std::string read(const fs::path& p) { std::ifstream f(p); return {std::istreambuf_iterator<char>(f), {}}; }
struct Field { std::string name; uint32_t type; Bytes value; };
struct Item { std::string name; uint32_t type; std::vector<uint64_t> dims; };
struct Fixture {
    std::vector<Field> fields;
    std::vector<Item> tensors;
    void text(std::string k, std::string v) { Bytes b; str(b, v); fields.push_back({k, 8, b}); }
    void number(std::string k, uint32_t v) { Bytes b; put(b, v); fields.push_back({k, 4, b}); }
    void array(std::string k, uint32_t v) {
        Bytes b; put<uint32_t>(b, 4); put<uint64_t>(b, 1); put(b, v); fields.push_back({k, 9, b});
    }
    void save(const fs::path& p) const {
        Bytes b, data;
        put<uint32_t>(b, 0x46554747); put<uint32_t>(b, 3);
        put<uint64_t>(b, tensors.size()); put<uint64_t>(b, fields.size());
        for (auto& f : fields) { str(b, f.name); put(b, f.type); b.insert(b.end(), f.value.begin(), f.value.end()); }
        for (size_t i = 0; i < tensors.size(); ++i) {
            auto& t = tensors[i]; str(b, t.name); put<uint32_t>(b, t.dims.size());
            uint64_t count = 1; for (auto d : t.dims) { put(b, d); count *= d; }
            put(b, t.type); put<uint64_t>(b, data.size());
            int block = 1, bytes = 2;
            if (!maya::block_geometry(t.type, block, bytes)) bytes = 2;  // malformed-type test
            data.resize(data.size() + count / block * bytes, uint8_t(i + 11));
            data.resize((data.size() + 31) / 32 * 32);
        }
        b.resize((b.size() + 31) / 32 * 32); b.insert(b.end(), data.begin(), data.end()); write(p, b);
    }
};
static Fixture fixture(bool full, uint32_t quant = 30) {
    Fixture f; const std::string a = full ? "hy_v4_dfly2" : "hy_v4_flash_dfly", k = a + ".";
    f.text("general.architecture", a); f.text("general.type", "drafter");
    if (full) f.text(k + "target_architecture", "hy_v4");
    f.number(k + "block_count", 1); f.number(k + "attention.head_count", 4);
    f.number(k + "block_size", 4); f.number(k + "num_speculative_tokens", 3);
    f.number(k + "mask_token_id", 7); f.number(k + "target_index_top_k", 2048);
    f.number(k + "embedding_length", 256); f.number(k + "attention.q_lora_rank", 256);
    f.number(k + "attention.kv_lora_rank", 256); f.array(k + "target_kv_layers", 0);
    const std::string p = "model.dfly_layers.", l = p + "0.", q = l + "self_attn.";
    f.tensors = {{q+"q_a_proj.weight", quant, {256,256}}, {q+"q_b_proj.weight",30,{256,256}},
        {q+"kv_a_proj_with_mqa.weight",30,{256,288}}, {q+"kv_b_proj.weight",30,{256,256}},
        {q+"linear_gate.weight",30,{256,128}}, {q+"o_proj.weight",30,{128,256}},
        {q+"learnable_sink_param",0,{4}}, {l+"mlp.up_proj.weight",30,{256,512}},
        {l+"mlp.gate_proj.weight",30,{256,512}}, {l+"mlp.down_proj.weight",30,{512,256}},
        {p+"mtp_fusion.eh_proj.weight",30,{512,256}}, {p+"mtp_fusion.gate",0,{256}},
        {p+"final_norm.weight",0,{256}}, {p+"hidden_correction.gate_proj.weight",30,{512,256}},
        {p+"hidden_correction.up_proj.weight",30,{512,256}}, {p+"hidden_correction.down_proj.weight",30,{256,256}}};
    return f;
}
static std::string geometry(bool full, const fs::path& model) {
    return std::string("arch ") + (full?"hy_v4":"hy_v4_flash") + "\nmodel_dir " + model.string() +
        "\nn_layer 1\nn_embd 256\nn_vocab 1024\nq_lora 256\nkv_lora 256\nrope_dim 32\nk_mla 64\nv_mla 32\nheads 4\nswa 0\nindexer 1\nswiglu_limit 0\nhc 1\nn_expert_latent 256\nn_ff_exp 256\nix_dim 64\nix_heads 4\nix_top_k 2048\nix_kpool " +
        (full?"0":"2") + "\nix_select_tail 1\n";
}
template<class Pack> void run(const fs::path& root, bool full) {
    fs::create_directories(root);
    std::ofstream(root/"hy4.txt") << geometry(full, root);
    write(root/"trunk file.bin", {3,4,5,6});
    const std::string index = "file 0 trunk file.bin\nfile 1 missing old.gguf\nt trunk F32 0 0 4 1\n"
                              "t model.dfly_layers.legacy F32 1 0 4 1\n";
    std::ofstream(root/"tensors.txt") << index;
    const auto head = root/"chosen head.gguf";
    std::string err;
    for (uint32_t type : {30u,13u,8u}) {
        fixture(full,type).save(head);
        Pack p; require(p.load(root.string(),err,head.string()), err);
        require(p.files.size()==2 && p.files[0]=="trunk file.bin", "file remapping");
        require(!p.get("model.dfly_layers.legacy"), "legacy tensor retained");
        auto t=p.get("model.dfly_layers.0.self_attn.q_a_proj.weight");
        require(t && t->type==maya::ggml_type_name(type) && *p.data(*t)==11, "selected type/offset/data");
        require(p.g.n_embd==256 && p.num("dfly_layers")==1 && p.num("dfly_tokens")==3, "geometry");
        require(*p.data(*p.get("trunk"))==3 && read(root/"tensors.txt")==index, "trunk changed");
    }
    Pack missing; require(!missing.load(root.string(),err), "legacy missing file ignored");
    write(root/"missing old.gguf", {1,2,3,4});
    Pack legacy; require(legacy.load(root.string(),err), err);
    require(legacy.get("model.dfly_layers.legacy") && legacy.files.size()==2, "legacy fallback");
    auto fails = [&](Fixture f, const std::string& message) {
        f.save(head); Pack p; require(!p.load(root.string(),err,head.string()), "accepted "+message);
        require(err.find("--drafter "+head.string()+":") == 0 && err.find(message)!=std::string::npos, err);
    };
    fails(fixture(!full), "expected a");
    auto f=fixture(full); f.fields.back().value.back()=1; fails(f,"target layer");
    f=fixture(full); for(auto& k:f.fields) if(k.name.find("embedding_length")!=std::string::npos) k.value[0]=1;
    fails(f,"embedding_length");
    f=fixture(full); f.tensors.erase(f.tensors.begin()); fails(f,"missing tensor");
    f=fixture(full); f.tensors[0].dims[1]=128; fails(f,"incompatible shape");
    f=fixture(full); f.tensors[0].type=999; fails(f,"unsupported GGUF tensor type");
    if(full) { f=fixture(full); for(auto& k:f.fields) if(k.name.find("target_index_top_k")!=std::string::npos) k.value[0]=1;
        fails(f,"indexer top-k"); }
    if (!full) {
        Fixture d = fixture(false);
        const std::string key = "hy_v4_flash_dfly.", prefix = "model.dfly_layers.";
        d.text(key+"mtp_fusion", "fuse012");
        d.number(key+"logit_correction", 1);
        d.number(key+"confidence_head", 1);
        d.number(key+"confidence_head_with_lc", 1);
        d.number(key+"sample_from_anchor", 1);
        d.tensors.resize(d.tensors.size()-3);  // remove the legacy hidden correction
        for (const char* gate : {"mtp_fusion.gate1", "mtp_fusion.gate2", "logit_correction.hidden_norm.weight",
                                 "logit_correction.embed_norm.weight"})
            d.tensors.push_back({prefix+gate, 0, {256}});
        const std::string lc = prefix+"logit_correction.";
        for (const auto& t : std::vector<Item>{
                 {lc+"gate_proj.weight", 30, {512,256}}, {lc+"up_proj.weight", 30, {512,256}},
                 {lc+"down_proj.weight", 30, {256,128}}, {lc+"out_proj.weight", 30, {128,1024}},
                 {lc+"slot_scale", 0, {3}}, {prefix+"confidence_head.proj.weight", 0, {384,1}},
                 {prefix+"confidence_head.proj.bias", 0, {1}}})
            d.tensors.push_back(t);
        d.save(head);
        Pack p;
        require(p.load(root.string(),err,head.string()),err);
        require(p.str("dfly_fusion")=="fuse012" && p.num("dfly_lc_rank")==128 &&
                p.num("dfly_conf_with_lc")==1 && p.num("dfly_sample_from_anchor")==1,"external DFly2.1");
        d.tensors.back().dims={2};
        fails(d,"confidence_head.proj.bias");
    }
    fixture(full).save(head); fs::resize_file(head, fs::file_size(head)-256);
    Pack truncated; require(!truncated.load(root.string(),err,head.string()) && err.find("past the end")!=std::string::npos, err);
    const auto before=maya::hy4_drafter::identity(head.string());
    fixture(full).save(head); require(before!=maya::hy4_drafter::identity(head.string()),"calibration identity unchanged");
    Pack absent; require(!absent.load(root.string(),err,(root/"absent.gguf").string()),"missing explicit file fell back");
}
int main() {
    const auto root=fs::temp_directory_path()/("maya-hy4-drafter-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    try { run<hy4::Pack>(root/"flash",false); run<hy4_full::Pack>(root/"full",true);
        fs::remove_all(root); std::cout << "Hy4 external drafter: PASS (full + Flash, host only)\n"; return 0;
    } catch(const std::exception& e) { fs::remove_all(root); std::cerr << e.what() << '\n'; return 1; }
}
