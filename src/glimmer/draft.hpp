#pragma once
// Glimmer DFlash-2. The target's input activations at layers 2,14,26,38,50
// are injected only after verification, never from rejected draft positions.
struct Draft : Network {
    static constexpr int F = 5, A = 1024, R = 256, K = 16;
    Tensor key[F], val[F], head;
    const maya::GgufFile &target;
    int capacity;
    float eps;
    Draft(const Model &m, ggml_backend_t backend, Tensor out, const Draft *owner)
        : Network(*m.draft, backend, owner), head(out), target(m.file), capacity(m.opt.ring()),
          eps(model.file.metadata().at("dflash.attention.layer_norm_rms_epsilon").num()) {
        for (int i = 0; i < F; i++) {
            key[i] = ggml_new_tensor_2d(tensors.get(), GGML_TYPE_F16, A, capacity);
            val[i] = ggml_dup_tensor(tensors.get(), key[i]);
        }
        cache.reset(ggml_backend_alloc_ctx_tensors(tensors.get(), gpu));
        check(bool(cache), "draft KV allocation failed");
        ggml_backend_buffer_clear(cache.get(), 0);
    }
    Tensor norm(string name, Tensor x) {
        return ggml_mul(c, ggml_rms_norm(c, x, eps), w.at(name + ".weight"));
    }
    Tensor qk(string p, Tensor x, Tensor pos, int heads) {
        auto y = ggml_reshape_3d(c, mm(p, x), D, heads, x->ne[1]);
        return ggml_rope_ext(c, norm(p + "_norm", y), pos, nullptr, D, GGML_ROPE_TYPE_NEOX, 1048576, 500000.f,
                             1, 0, 1, 0, 0);
    }
    Tensor store(Tensor buf, Tensor x, Tensor rows) {
        auto t = ggml_set_rows(c, buf, ggml_reshape_2d(c, x, A, rows->ne[0]), rows);
        ggml_build_forward_expand(graph, t);
        return t;
    }
    void positions(Tensor pos, Tensor rows, int start, int n) {
        Tokens p(n);
        vector<int64_t> r(n);
        for (int i = 0; i < n; ++i) {
            p[i] = start + i;
            r[i] = p[i] % capacity;
        }
        put(pos, p);
        put(rows, r);
    }
    void inject(const vector<float> &features, int start, int n) {
        begin();
        auto in = input(GGML_TYPE_F32, E * F, n), pos = input(GGML_TYPE_I32, n),
             rows = input(GGML_TYPE_I64, n);
        auto x = norm("enc.output_norm", mm("fc", in));
        for (int i = 0; i < F; ++i) {
            auto p = prefix(i);
            store(key[i], qk(p + "attn_k", x, pos, 8), rows);
            store(val[i], mm(p + "attn_v", x), rows);
        }
        prepare();
        put(in, features);
        positions(pos, rows, start, n);
        compute();
    }
    // A two-tap dynamic causal convolution inside this block only. Each
    // coefficient is broadcast over 16 adjacent hidden channels.
    Tensor conv(string p, Tensor x, Tensor dynamic, int side) {
        const int n = x->ne[1], groups = E / 16;
        auto base = w.at(p + "_conv_base");
        Tensor result = nullptr;
        for (int tap = 0; tap < 2; ++tap) {
            int offset = side * 2 + tap;
            auto b = ggml_view_2d(c, base, 16, groups, 16 * 4, offset * E * 4);
            auto d = ggml_view_2d(c, dynamic, groups, n, dynamic->nb[1], offset * groups * 4);
            d = ggml_reshape_3d(c, ggml_cont(c, d), 1, groups, n);
            auto coeff = ggml_add(c, ggml_repeat_4d(c, d, 16, groups, n, 1), b);
            auto src =
                tap ? ggml_pad_ext(c, ggml_view_2d(c, x, E, n - 1, x->nb[1], 0), 0, 0, 1, 0, 0, 0, 0, 0) : x;
            auto term = ggml_mul(c, ggml_reshape_2d(c, coeff, E, n), src);
            result = tap ? ggml_add(c, result, term) : term;
        }
        return result;
    }
    static void decode_row(const maya::GgufFile &f, const string &name, int id, float *out) {
        auto &t = *f.find(name);
        auto ty = ggml_type(t.type);
        auto fn = ggml_get_type_traits(ty)->to_float;
        check(fn != nullptr && id >= 0 && id < int(t.shape[1]), "bad DFlash table row");
        fn(f.tensor_data(t) + size_t(id) * ggml_row_size(ty, t.shape[0]), out, t.shape[0]);
    }
    Tokens predict(int anchor, int start, int count, float threshold) {
        begin();
        const int n = count + 1, width = min(capacity, padded(start + n));
        auto in = input(GGML_TYPE_F32, E, n), pos = input(GGML_TYPE_I32, n), rows = input(GGML_TYPE_I64, n);
        auto mask = input(GGML_TYPE_F16, width, n);
        auto x = in;
        for (int i = 0; i < F; ++i) {
            auto p = prefix(i);
            auto u = norm(p + "attn_norm", x), dyn = mm(p + "attn_conv_proj", u);
            u = conv(p + "attn", u, dyn, 0);
            auto q = qk(p + "attn_q", u, pos, H);
            auto k = store(key[i], qk(p + "attn_k", u, pos, 8), rows);
            auto v = store(val[i], mm(p + "attn_v", u), rows);
            auto view = [&](Tensor t) {
                return ggml_permute(c, ggml_view_3d(c, t, D, 8, width, D * 2, A * 2, 0), 0, 2, 1, 3);
            };
            auto attn = ggml_flash_attn_ext(c, ggml_permute(c, q, 0, 2, 1, 3), view(k), view(v), mask,
                                            1.f / sqrtf(D), 0, 0);
            ggml_prec_set_acc(attn, GGML_PREC_F32);
            u = mm(p + "attn_output", ggml_reshape_2d(c, attn, D * H, n));
            x = ggml_add(c, conv(p + "attn", u, dyn, 1), x);
            u = norm(p + "ffn_norm", x);
            dyn = mm(p + "ffn_conv_proj", u);
            u = conv(p + "ffn", u, dyn, 0);
            auto ff = mm(p + "ffn_down", ggml_swiglu_split(c, mm(p + "ffn_gate", u), mm(p + "ffn_up", u)));
            x = ggml_add(c, conv(p + "ffn", ff, dyn, 1), x);
        }
        x = norm("output_norm", x);
        auto logits = ggml_mul_mat(c, head, x);
        auto ids = ggml_top_k(c, logits, K);
        auto unary = ggml_get_rows(c, ggml_reshape_3d(c, logits, 1, V, n), ids);
        auto gate = mm("selector_hidden", x);
        output(ids);
        output(unary);
        output(gate);
        prepare();
        vector<float> tokens(E * n);
        decode_row(target, "token_embd.weight", anchor, tokens.data());
        decode_row(target, "token_embd.weight", 201818, tokens.data() + E);
        for (int j = 2; j < n; j++)
            copy_n(tokens.data() + E, E, tokens.data() + j * E);
        put(in, tokens);
        positions(pos, rows, start, n);
        vector<uint16_t> bias(size_t(width) * n, 0xfc00);
        for (int i = 0; i < n; ++i)
            for (int j = max(0, start + i - W + 1); j < start + n; ++j)
                bias[i * width + j % capacity] = 0;
        put(mask, bias);
        compute();
        Tokens candidates(K * n), result;
        vector<float> scores(K * n), g(R * n);
        ggml_backend_tensor_get(ids, candidates.data(), 0, K * n * 4);
        ggml_backend_tensor_get(unary, scores.data(), 0, K * n * 4);
        ggml_backend_tensor_get(gate, g.data(), 0, R * n * 4);
        // Only the previously selected predecessor is needed during a greedy walk.
        // The target sampler still samples independently from the full vocabulary.
        for (int i = 1; i < n; i++) {
            float prev[R], next[R];
            decode_row(model.file, "selector_predecessor.weight", anchor, prev);
            for (int j = 0; j < R; j++)
                prev[j] *= g[i * R + j];
            auto s = scores.data() + i * K;
            for (int k = 0; k < K; k++) {
                decode_row(model.file, "selector_successor.weight", candidates[i * K + k], next);
                s[k] = inner_product(prev, prev + R, next, s[k]);
                check(isfinite(s[k]), "nonfinite DFlash score");
            }
            int best = max_element(s, s + K) - s;
            float sum = 0;
            for (int k = 0; k < K; k++)
                sum += expf(s[k] - s[best]);
            if (1.f / sum < threshold)
                break;
            anchor = candidates[i * K + best];
            result.push_back(anchor);
            if (anchor == 200001 || anchor == 200008)
                break;
        }
        return result;
    }
};
