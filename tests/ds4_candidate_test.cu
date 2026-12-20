// Fixed-width candidate indexer and top-k against the ordinary decode kernels.
#include "ds4_kernels.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace maya::ds4;
static void check(cudaError_t e) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(e));
        std::exit(2);
    }
}
template<class T> static T* gpu(const std::vector<T>& v) {
    T* p = nullptr;
    check(cudaMalloc(&p, v.size() * sizeof(T)));
    check(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
template<class T> static void equal(T* a, T* b, size_t n) {
    std::vector<T> x(n), y(n);
    check(cudaMemcpy(x.data(), a, n * sizeof(T), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(y.data(), b, n * sizeof(T), cudaMemcpyDeviceToHost));
    if (std::memcmp(x.data(), y.data(), n * sizeof(T))) {
        std::fprintf(stderr, "mismatch in %zu values\n", n);
        std::exit(1);
    }
}
template<class F> static float time_us(F launch) {
    cudaEvent_t a, b;
    check(cudaEventCreate(&a));
    check(cudaEventCreate(&b));
    for (int i = 0; i < 10; ++i) launch();
    check(cudaEventRecord(a));
    for (int i = 0; i < 100; ++i) launch();
    check(cudaEventRecord(b));
    check(cudaEventSynchronize(b));
    float ms = 0;
    check(cudaEventElapsedTime(&ms, a, b));
    check(cudaEventDestroy(a));
    check(cudaEventDestroy(b));
    return ms * 10;
}
// A consumer layer has new queries and its own window, but the same compressed rows.
static void shared_rows(std::mt19937& rnd) {
    constexpr int D = 512, H = 4, T = 6, N = 2048;
    std::vector<float> x(N * D);
    for (float& v : x) v = (int(rnd() % 1001) - 500) * .002f;
    auto dx = gpu(x), sink = gpu(std::vector<float>(H));
    auto packed = gpu(std::vector<uint8_t>(N * kv_row_bytes(kKvFp4, D)));
    Finish fp{};
    fp.quant = 2;
    fp.pdst = packed;
    fp.pdst_stride = kv_row_bytes(kKvFp4, D);
    finish(dx, N, D, D, fp, nullptr);
    std::vector<int> sel(T * N);
    for (int i = 0; i < T * N; ++i) sel[i] = (i * 331 + i / N) % N;
    auto ids = gpu(sel);
    for (int i = 0; i < T * N; ++i) sel[i] = i % N;
    auto ordered = gpu(sel);
    auto win = gpu(std::vector<uint16_t>(8 * D, 0x3e80));
    auto a = gpu(std::vector<float>(T * H * D)), b = gpu(std::vector<float>(T * H * D));
    AttnScratch scr{gpu(std::vector<uint16_t>(T * N * D)), T, N};
    for (int k : {512, 2048}) for (int rows = 1; rows <= T; ++rows) {
        AttnRows r{};
        for (int i = 0; i < rows; ++i) {
            r.nsel[i] = k - i;
            r.nwin[i] = 2 + i;
        }
        auto run = [&](float* q, float* out, bool reuse, int mode = 0) {
            sparse_attn(q, win, packed, ids, N, r, sink, H, D, rows, .0442f, out, nullptr,
                        kKvFp4, mode, &scr, nullptr, nullptr, nullptr, reuse);
        };
        run(dx, a, false);
        r.nwin[0] = 5;
        run(dx + T * H * D, b, true);
        run(dx + T * H * D, a, false);
        equal(a, b, rows * H * D);
        if (rows < 2) continue;
        run(dx + T * H * D, b, false, kAttnVerify);
        equal(a, b, rows * H * D);

        // Only a causal prefix can share one unpack across queries.
        std::swap(ids, ordered);
        for (int i = 0; i < rows; ++i) r.nsel[i] = k - rows + i + 1;
        run(dx, a, false);
        run(dx, b, false, kAttnVerifyPrefix);
        equal(a, b, rows * H * D);
        run(dx + T * H * D, b, true, kAttnVerifyPrefix);
        run(dx + T * H * D, a, false);
        equal(a, b, rows * H * D);
        std::swap(ids, ordered);
    }
    for (void* p : std::vector<void*>{dx, sink, packed, ids, ordered, win, a, b, scr.rows}) check(cudaFree(p));
    std::puts("shared KV attention matched");
}

int main() {
    constexpr int N = 16384, C = N / 8, T = 8, S = 2050;
    std::mt19937 rnd(1234);
    shared_rows(rnd);
    std::vector<int> blocks(T * C);
    std::vector<float> q(T * 32 * 128), w(T * 64), vals(T * N);
    for (auto& f : q) f = (int(rnd() % 1001) - 500) * 0.001f;
    for (auto& f : w) f = float(rnd() % 101) * 0.01f;
    const size_t rb = kv_row_bytes(kKvFp4p, 128);
    std::vector<uint8_t> cache(N * rb);
    for (size_t i = 0; i < cache.size(); ++i)
        cache[i] = i % rb < 64 ? uint8_t(rnd()) : uint8_t(124 + rnd() % 6);
    Rows lim{}, sel{};
    for (int t = 0; t < T; ++t) {
        lim.n[t] = N - t;
        lim.k[t] = C;
        sel.n[t] = N;
        for (int j = 0; j < C; ++j) blocks[t * C + j] = j;
        std::shuffle(blocks.begin() + t * C, blocks.begin() + (t + 1) * C, rnd);
    }
    auto dq = gpu(q), dw = gpu(w), a = gpu(vals), b = gpu(vals);
    auto dc = gpu(cache);
    auto cand = gpu(blocks), ia = gpu(std::vector<int>(T * S, -1)), ib = gpu(std::vector<int>(T * S, -1));
    TopkScratch sc{};
    sc.T = T;
    sc.K = 2048;
    sc.decode16 = true;
    for (int rows : {1, 2, 3, 4, 5, 6, 8}) {
        auto score = [&](bool fast) {
            index_score(dq, dw, dc, 32, 128, rows, N, cand, C, 8, lim, fast ? b : a, N, nullptr, kKvFp4p, false, fast);
        };
        score(false);
        score(true);
        equal(a, b, rows * N);
        std::printf("T=%d score %.2f / %.2f us\n", rows, time_us([&]{ score(false); }), time_us([&]{ score(true); }));
        for (int k : {512, 2048}) {
            for (int t = 0; t < T; ++t) sel.k[t] = k;
            auto run = [&](bool fast) {
                topk(a, N, rows, sel, cand, C, 8, fast ? ib : ia, S, nullptr, fast ? &sc : nullptr);
            };
            for (int pattern : {0, 1, 2, 3}) {
                if (pattern == 0) score(false);
                else {
                    for (auto& v : vals) v = pattern == 1 ? 1.f : pattern == 2 ? float(int(rnd() % 17) - 8)
                                                                              : float(int(rnd() % 1000000) - 500000);
                    check(cudaMemcpy(a, vals.data(), vals.size() * sizeof(float), cudaMemcpyHostToDevice));
                }
                check(cudaMemset(ia, 0xff, T * S * sizeof(int)));
                check(cudaMemset(ib, 0xff, T * S * sizeof(int)));
                run(false);
                run(true);
                equal(ia, ib, T * S);
                if (pattern == 0) std::printf("T=%d k=%d topk %.2f / %.2f us\n", rows, k,
                                               time_us([&]{ run(false); }), time_us([&]{ run(true); }));
            }
        }
    }
    for (void* p : std::vector<void*>{dq, dw, a, b, dc, cand, ia, ib}) check(cudaFree(p));
    std::puts("candidate scores, indices, ties and guards matched");
}
