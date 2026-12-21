#pragma once
// Included by model.cpp. Keep both auxiliary networks on the existing CUDA
// backends so their scratch allocations and copies are explicitly ordered.
struct Companion {
    maya::GgufFile file;
    uint64_t bytes = 0;
    explicit Companion(const string &path, bool draft) : file(path) {
        const auto &md = file.metadata();
        auto num = [&](string key, int v) { check(md.at(key).num() == v, "unexpected " + key); };
        vector<pair<uint64_t, uint64_t>> ranges;
        auto weight = [&](string name, initializer_list<uint64_t> shape, bool matrix = false) {
            auto t = file.find(name);
            check(t && t->shape.size() >= shape.size() && t->shape.size() <= 4 &&
                      equal(shape.begin(), shape.end(), t->shape.begin()) &&
                      all_of(t->shape.begin() + shape.size(), t->shape.end(), [](auto n) { return n == 1; }),
                  "missing or wrong shape: " + name);
            check(matrix ? t->type == GGML_TYPE_BF16 ||
                               (draft && (t->type == GGML_TYPE_Q8_0 || t->type == GGML_TYPE_Q4_K))
                         : t->type == GGML_TYPE_F32,
                  "unsupported type: " + name);
            uint64_t len = ggml_row_size(ggml_type(t->type), t->shape[0]);
            for (size_t i = 1; i < t->shape.size(); ++i)
                len *= t->shape[i];
            uint64_t size = file.file_size() - file.data_start();
            check(t->offset <= size && len <= size - t->offset, "truncated " + name);
            ranges.emplace_back(t->offset, t->offset + len);
            bytes += len;
        };
        if (draft) {
            check(md.at("general.architecture").s == "dflash", "expected a Glimmer DFlash-2 model");
            num("tokenizer.ggml.mask_token_id", 201818);
            for (auto [key, v] : map<string, int>{{"block_count", 5},
                                                  {"embedding_length", E},
                                                  {"attention.head_count", 32},
                                                  {"attention.head_count_kv", 8},
                                                  {"attention.sliding_window", W},
                                                  {"attention.key_length", D},
                                                  {"attention.value_length", D},
                                                  {"block_size", 16},
                                                  {"conv_kernel_size", 2},
                                                  {"conv_group_size", 16},
                                                  {"selector_rank", 256},
                                                  {"selector_top_k", 16},
                                                  {"rope.freq_base", 500000},
                                                  {"attention.causal", 0}})
                num("dflash." + key, v);
            auto &taps = md.at("dflash.target_layers").items;
            check(taps.size() == 5, "incorrect feature count");
            for (int i = 0; i < 5; ++i) {
                check(taps[i].u == uint64_t(2 + 12 * i), "unexpected Glimmer target layers");
                auto p = prefix(i);
                for (string side : {"attn", "ffn"}) {
                    weight(p + side + "_norm.weight", {E});
                    weight(p + side + "_conv_proj.weight", {E, 1664}, true);
                    weight(p + side + "_conv_base", {E, 2, 2});
                }
                for (string key : {"attn_q_norm", "attn_k_norm"})
                    weight(p + key + ".weight", {D});
                for (string key : {"attn_k", "attn_v"})
                    weight(p + key + ".weight", {E, 1024}, true);
                weight(p + "attn_q.weight", {E, 4096}, true);
                weight(p + "attn_output.weight", {4096, E}, true);
                weight(p + "ffn_down.weight", {FF, E}, true);
                for (string key : {"ffn_up", "ffn_gate"})
                    weight(p + key + ".weight", {E, FF}, true);
            }
            weight("fc.weight", {E * 5, E}, true);
            weight("enc.output_norm.weight", {E});
            weight("output_norm.weight", {E});
            weight("selector_hidden.weight", {E, 256}, true);
            for (string key : {"selector_predecessor", "selector_successor"})
                weight(key + ".weight", {256, V}, true);
        } else {
            check(md.at("general.architecture").s == "clip" &&
                      md.at("clip.vision.projector_type").s == "muse-glimmer-1.5",
                  "expected Muse Glimmer 1.5 projector");
            num("clip.vision.projection_dim", E);
            num("clip.vision.attention.head_count", 16);
            num("clip.vision.block_count", 50);
            num("clip.vision.patch_size", 14);
            num("clip.vision.spatial_merge_size", 2);
            weight("v.patch_embd.weight", {14, 14, 3, 1536});
            weight("v.patch_embd.weight.1", {14, 14, 3, 1536});
            weight("v.position_embd.weight", {1536, 1024});
            auto norm = [&](string key) {
                weight(key + ".weight", {1536});
                weight(key + ".bias", {1536});
            };
            norm("v.pre_ln");
            norm("v.post_ln");
            for (int i = 0; i < 50; ++i) {
                auto p = "v." + prefix(i);
                norm(p + "ln1");
                norm(p + "ln2");
                for (string key : {"attn_q", "attn_k", "attn_v", "attn_out", "ffn_up", "ffn_down"}) {
                    uint64_t a = key == "ffn_down" ? 8960 : 1536, b = key == "ffn_up" ? 8960 : 1536;
                    weight(p + key + ".weight", {a, b}, true);
                    weight(p + key + ".bias", {b});
                }
            }
            weight("mm.0.weight", {6144, 4096}, true);
            weight("mm.1.weight", {4096, 4096}, true);
            weight("mm.2.weight", {4096, E}, true);
        }
        check(ranges.size() == file.tensors().size(), "unexpected companion tensors");
        sort(ranges.begin(), ranges.end());
        for (size_t i = 1; i < ranges.size(); ++i)
            check(ranges[i - 1].second <= ranges[i].first, "overlapping tensors");
    }
};

struct Network {
    const Companion &model;
    ggml_backend_t gpu;
    Context tensors = context(2 * MiB);
    Buffer weights{nullptr, ggml_backend_buffer_free}, cache{nullptr, ggml_backend_buffer_free};
    map<string, Tensor> w;
    unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> alloc{nullptr, ggml_gallocr_free};
    Context graph_ctx{nullptr, ggml_free};
    ggml_context *c = nullptr;
    ggml_cgraph *graph = nullptr;
    Network(const Companion &m, ggml_backend_t backend, const Network *owner) : model(m), gpu(backend) {
        alloc.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu)));
        if (owner) {
            borrow_weights(tensors.get(), w, owner->w);
            return;
        }
        for (auto &t : m.file.tensors()) {
            vector<int64_t> shape(t.shape.begin(), t.shape.end());
            auto a = ggml_new_tensor(tensors.get(), ggml_type(t.type), shape.size(), shape.data());
            ggml_set_name(a, t.name.c_str());
            w.emplace(t.name, a);
        }
        weights.reset(ggml_backend_alloc_ctx_tensors(tensors.get(), gpu));
        check(bool(weights), "companion weights allocation failed");
        ggml_backend_buffer_set_usage(weights.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (auto &t : m.file.tensors()) {
            auto a = w.at(t.name);
            ggml_backend_tensor_set(a, m.file.tensor_data(t), 0, ggml_nbytes(a));
        }
    }
    void begin() {
        graph_ctx = context(12 * MiB);
        c = graph_ctx.get();
        graph = ggml_new_graph_custom(c, 8192, false);
    }
    Tensor input(ggml_type type, int a, int b = 1) {
        auto t = ggml_new_tensor_2d(c, type, a, b);
        ggml_set_input(t);
        return t;
    }
    void output(Tensor t) {
        ggml_set_output(t);
        ggml_build_forward_expand(graph, t);
    }
    void prepare() {
        for (int i = 0; i < ggml_graph_n_nodes(graph); i++) {
            auto node = ggml_graph_node(graph, i);
            check(ggml_backend_supports_op(gpu, node),
                  string("CUDA companion op unsupported: ") + ggml_op_desc(node));
        }
        check(ggml_gallocr_alloc_graph(alloc.get(), graph), "companion graph allocation failed");
    }
    void compute() {
        check(ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS, "companion compute failed");
    }
    Tensor mm(string name, Tensor a) { return ggml_mul_mat(c, w.at(name + ".weight"), a); }
    template <class T> void put(Tensor t, const vector<T> &x) {
        check(ggml_nbytes(t) == sizeof(T) * x.size(), "bad companion input size");
        ggml_backend_tensor_set(t, x.data(), 0, ggml_nbytes(t));
    }
};
