// CUDA regression test with synthetic Q/K/V. No model or reference checkout required.
#include "model.hpp"
#include "mask.h"
#include "ggml-alloc.h"
#include "ggml-cuda.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>

using namespace std;
using namespace glimmer;

static void check(ggml_backend_t gpu, int start, int n, int window, bool draft, int chunk = 512) {
    Options opt;
    opt.chunk = chunk;
    const int end = start + n, full = (end + 255) / 256 * 256;
    const int cap = window ? opt.ring() : full;
    const bool wrapped = window && !draft && full > cap;
    const int width = draft ? min(full, cap) : wrapped ? min(full, opt.scratch_width()) : full;
    const int base = draft ? 0 : full - width;
    cout << "start=" << start << " n=" << n << " width=" << width << " base=" << base
         << " draft=" << draft << endl;

    unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init({2 << 20, nullptr, true}), ggml_free);
    auto c = ctx.get();
    auto mask = ggml_new_tensor_2d(c, GGML_TYPE_F16, width, n);
    auto rows = ggml_new_tensor_1d(c, GGML_TYPE_I64, n);
    auto scatter = wrapped ? ggml_new_tensor_1d(c, GGML_TYPE_I64, cap) : nullptr;
    auto graph = ggml_new_graph(c);
    auto q = ggml_new_tensor_3d(c, GGML_TYPE_F32, D, n, H);
    ggml_tensor *out[2]{}, *kv[2][2]{}, *ref = nullptr;
    if (base) {
        ref = ggml_new_tensor_2d(c, GGML_TYPE_F16, full, n);
        for (int i = 0; i < 2; ++i) {
            for (auto &t : kv[i])
                t = ggml_new_tensor_3d(c, GGML_TYPE_F16, D, KV, i ? width : full);
            out[i] = ggml_flash_attn_ext(c, q, ggml_permute(c, kv[i][0], 0, 2, 1, 3),
                                         ggml_permute(c, kv[i][1], 0, 2, 1, 3),
                                         i ? mask : ref, 1.f / sqrtf(D), 0, 0);
            ggml_prec_set_acc(out[i], GGML_PREC_F32);
            out[i]->op_params[5] = i ? base : 0;
            ggml_build_forward_expand(graph, out[i]);
        }
    }
    unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
        ggml_backend_alloc_ctx_tensors(c, gpu), ggml_backend_buffer_free);
    if (!buffer)
        throw runtime_error("CUDA allocation failed");
    make_mask(gpu, mask, rows, scatter, start, cap, window, draft);
    ggml_backend_synchronize(gpu);
    vector<int64_t> r(n), dest(cap);
    vector<uint16_t> result(size_t(n) * width), expected(result.size(), 0xfc00);
    ggml_backend_tensor_get(rows, r.data(), 0, ggml_nbytes(rows));
    ggml_backend_tensor_get(mask, result.data(), 0, ggml_nbytes(mask));
    if (wrapped) {
        ggml_backend_tensor_get(scatter, dest.data(), 0, ggml_nbytes(scatter));
        for (int k = end - cap; k < end; ++k)
            if (dest[k % cap] != k - base)
                throw runtime_error("incorrect ring rotation");
    }
    for (int i = 0; i < n; ++i) {
        const int pos = start + i;
        if (r[i] != pos % cap)
            throw runtime_error("incorrect KV row");
        for (int k = window ? max(0, pos - window + 1) : 0; k < (draft ? end : pos + 1); ++k) {
            const int col = draft ? k % cap : k - base;
            if (col < (base ? 256 : 0) || col >= width)
                throw runtime_error("active key outside the compact range");
            expected[size_t(i) * width + col] = 0;
        }
    }
    if (result != expected)
        throw runtime_error("incorrect CUDA mask");
    if (!base)
        return;

    make_mask(gpu, ref, rows, nullptr, start, full, window, false);
    mt19937 rng(37);
    vector<float> queries(ggml_nelements(q));
    for (auto &x : queries)
        x = (int(rng() % 1024) - 512) / 256.f;
    ggml_backend_tensor_set(q, queries.data(), 0, ggml_nbytes(q));
    for (int j = 0; j < 2; ++j) {
        vector<uint16_t> x(ggml_nelements(kv[0][j]));
        for (auto &v : x)
            v = (rng() & 0x8000) | (0x3000 + rng() % 4096);
        for (int i = 0; i < 2; ++i)
            ggml_backend_tensor_set(kv[i][j], x.data() + i * base * KV * D, 0, ggml_nbytes(kv[i][j]));
    }
    if (ggml_backend_graph_compute(gpu, graph) != GGML_STATUS_SUCCESS)
        throw runtime_error("attention failed");
    vector<float> a(ggml_nelements(out[0])), b(a.size());
    ggml_backend_tensor_get(out[0], a.data(), 0, ggml_nbytes(out[0]));
    ggml_backend_tensor_get(out[1], b.data(), 0, ggml_nbytes(out[1]));
    if (a != b)
        throw runtime_error("compact attention differs from full attention");
}

int main(int argc, char **argv) {
    unique_ptr<ggml_backend, decltype(&ggml_backend_free)> gpu(
        ggml_backend_cuda_init(argc > 1 ? stoi(argv[1]) : 0), ggml_backend_free);
    if (!gpu)
        throw runtime_error("CUDA backend unavailable");
    check(gpu.get(), 65530, 17, 0, false);
    for (int start : {0, 2047, 2812, 3327, 8191, 65531})
        check(gpu.get(), start, 9, W, true);
    for (int start : {2047, 2815, 3328, 4095, 8191, 65535})
        check(gpu.get(), start, 1, W, false);
    check(gpu.get(), 65531, 9, W, false);
    check(gpu.get(), 8192, 241, W, false, 241);
    check(gpu.get(), 32768, 145, W, false);
    check(gpu.get(), 32768, 512, W, false);
    check(gpu.get(), 8192, 1024, W, false, 1024);
    cout << "Glimmer masks and SWA OK" << endl;
}
