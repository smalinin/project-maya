#pragma once
// Glimmer 1.5 ViT. Each call processes one still image or one temporal pair.
// The server supplies Lanczos-resized, tightly packed RGB8, never file paths to a decoder.
struct Vision : Network {
    using Network::Network;
    vector<float> encode(int width, int height, int frames, span<const uint8_t> rgb) {
        const int pf = frames == 2 ? 2 : 1, nx = width / 14, ny = height / 14, n = nx * ny;
        const int px = nx / pf, py = ny / pf, pooled = px * py, out = pooled / 4;
        check((frames == 1 || frames == 2) && width > 0 && height > 0 && width % (28 * pf) == 0 &&
                  height % (28 * pf) == 0 && out <= (frames == 2 ? 256 : 4096) &&
                  rgb.size() == size_t(width) * height * 3 * frames,
              "invalid Glimmer pixel grid");
        begin();
        auto pixels = ggml_new_tensor_4d(c, GGML_TYPE_F32, width, height, 3, frames);
        ggml_set_input(pixels);
        auto perm = input(GGML_TYPE_I32, n), inverse = input(GGML_TYPE_I32, n),
             shuffle = input(GGML_TYPE_I32, pooled);
        auto cols = input(GGML_TYPE_I32, n), rows = input(GGML_TYPE_I32, n);
        auto mask = input(GGML_TYPE_F16, n, n);
        auto patch = [&](int side) {
            auto frame = ggml_view_3d(c, pixels, width, height, 3, pixels->nb[1], pixels->nb[2],
                                      (side && frames == 2) ? pixels->nb[3] : 0);
            return ggml_conv_2d(c, w.at(side ? "v.patch_embd.weight.1" : "v.patch_embd.weight"), frame, 14,
                                14, 0, 0, 1, 1);
        };
        auto pos = ggml_reshape_3d(c, w.at("v.position_embd.weight"), 1536, 32, 32);
        pos =
            ggml_interpolate(c, ggml_permute(c, pos, 2, 0, 1, 3), nx, ny, 1536, 1, GGML_SCALE_MODE_BILINEAR);
        pos = ggml_cont_2d(c, ggml_permute(c, pos, 1, 2, 0, 3), 1536, n);
        auto x = ggml_add(c, patch(0), patch(1));
        x = ggml_cont(c, ggml_transpose(c, ggml_reshape_2d(c, x, n, 1536)));
        x = ggml_get_rows(c, ggml_add(c, x, pos), perm);
        auto affine = [&](string name, Tensor a) { return ggml_add(c, mm(name, a), w.at(name + ".bias")); };
        auto ln = [&](string name, Tensor a) {
            return ggml_add(c, ggml_mul(c, ggml_norm(c, a, 1.e-5f), w.at(name + ".weight")),
                            w.at(name + ".bias"));
        };
        x = ln("v.pre_ln", x);
        for (int i = 0; i < 50; ++i) {
            auto p = "v." + prefix(i);
            auto u = ln(p + "ln1", x);
            auto project = [&](string name, bool rope) {
                auto a = ggml_reshape_3d(c, affine(p + name, u), 96, 16, n);
                if (rope) {
                    a = ggml_rope_ext(c, a, cols, nullptr, 48, 0, 0, 10000.f, 1, 0, 1, 0, 0);
                    a = ggml_rope_set_offset(
                        ggml_rope_ext(c, a, rows, nullptr, 48, 0, 0, 10000.f, 1, 0, 1, 0, 0), 48);
                }
                if (name != "attn_q")
                    a = ggml_cast(c, a, GGML_TYPE_F16);
                return ggml_permute(c, a, 0, 2, 1, 3);
            };
            auto q = project("attn_q", true), k = project("attn_k", true), v = project("attn_v", false);
            auto attn = ggml_flash_attn_ext(c, q, k, v, ((i + 1) % 4 && i != 49) ? mask : nullptr,
                                            1.f / sqrtf(96.f), 0, 0);
            ggml_prec_set_acc(attn, GGML_PREC_F32);
            x = ggml_add(c, affine(p + "attn_out", ggml_reshape_2d(c, attn, 1536, n)), x);
            u = ln(p + "ln2", x);
            x = ggml_add(c, x, affine(p + "ffn_down", ggml_gelu_erf(c, affine(p + "ffn_up", u))));
        }
        x = ggml_get_rows(c, ln("v.post_ln", x), inverse);
        if (pf == 2) {
            x = ggml_cont(c, ggml_permute(c, ggml_reshape_3d(c, x, 1536, nx, ny), 2, 0, 1, 3));
            x = ggml_pool_2d(c, x, GGML_OP_POOL_AVG, 2, 2, 2, 2, 0, 0);
            x = ggml_cont_2d(c, ggml_permute(c, x, 1, 2, 0, 3), 1536, pooled);
        }
        x = ggml_reshape_3d(c, ggml_get_rows(c, x, shuffle), 1536, 4, out);
        x = ggml_cont_2d(c, ggml_permute(c, x, 1, 0, 2, 3), 6144, out);
        x = mm("mm.2", ggml_gelu_erf(c, mm("mm.1", ggml_gelu_erf(c, mm("mm.0", x)))));
        output(x);
        prepare();
        vector<float> planar(rgb.size());
        for (int i = 0, area = width * height; i < frames * area; ++i)
            for (int j = 0; j < 3; ++j)
                planar[(i / area * 3 + j) * area + i % area] = (rgb[3 * i + j] / 255.f - .5f) * 2;
        put(pixels, planar);
        Tokens order, inv(n), xpos, ypos, ds;
        vector<uint16_t> bias(size_t(n) * n, 0xfc00);
        for (int by = 0; by < ny; by += 32)
            for (int bx = 0; bx < nx; bx += 32) {
                int first = order.size();
                for (int y = by; y < min(ny, by + 32); ++y)
                    for (int j = bx; j < min(nx, bx + 32); ++j) {
                        inv[y * nx + j] = order.size();
                        order.push_back(y * nx + j);
                        xpos.push_back(j + 1);
                        ypos.push_back(y + 1);
                    }
                for (size_t j = first; j < order.size(); ++j)
                    fill_n(bias.data() + j * n + first, order.size() - first, 0);
            }
        for (int y = 0; y < py; y += 2)
            for (int j = 0; j < px; j += 2)
                for (int a : {0, 1})
                    for (int b : {0, 1})
                        ds.push_back((y + a) * px + j + b);
        put(mask, bias);
        put(perm, order);
        put(inverse, inv);
        put(cols, xpos);
        put(rows, ypos);
        put(shuffle, ds);
        compute();
        vector<float> result(E * out);
        ggml_backend_tensor_get(x, result.data(), 0, ggml_nbytes(x));
        check(all_of(result.begin(), result.end(), [](float v) { return isfinite(v); }),
              "nonfinite vision embeddings");
        return result;
    }
};
