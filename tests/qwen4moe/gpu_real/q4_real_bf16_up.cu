// Project Maya - qwen4moe
//
// CUDA regression / microbench for BF16 routed gate/up at Qwen4's real FFN shape. Build against a CUDA build:
// nvcc -O3 -std=c++17 -Isrc/qwen4moe tests/qwen4moe/gpu_real/q4_real_bf16_up.cu \
//   build/libq4_gpu.a build/libq4_core.a -lcudart -lpthread -ldl -o build/q4_real_bf16_up
// Run on a free GPU, selected by CUDA_VISIBLE_DEVICES.
#include "gpu/q4k_moe.h"
#include "gpu/q4k_moefast.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {

constexpr int E = 2048, F = 512, K = 8, NE = 32, TMAX = 8, SELSETS = 4;
constexpr int LDX = E + 4, LDA = F + 7, LSEL = K + 1;

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

template <typename T> struct buffer {
    T * p = nullptr;
    explicit buffer(size_t n) { check(cudaMalloc((void **) &p, n * sizeof(T))); }
    buffer(const buffer &) = delete;
    ~buffer() { cudaFree(p); }
    void put(const std::vector<T> & v) {
        check(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> get(size_t n) const {
        std::vector<T> v(n);
        check(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};

uint32_t rand32() {
    static uint32_t x = 0x9e3779b9u;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return x;
}

q4_wdesc weight(const uint16_t * data, int n_in, int n_out) {
    q4_wdesc w{};
    w.data = reinterpret_cast<const uint8_t *>(data);
    w.type = q4::T_BF16;
    w.n_in = n_in;
    w.n_out = n_out;
    w.row_bytes = n_in * sizeof(uint16_t);
    w.expert_stride = n_out * w.row_bytes;
    return w;
}

using launch = void (*)(q4g_stream_t, const q4a_moe &);

float time_us(launch kernel, q4a_moe a, const int32_t * sel) {
    constexpr int n = 160;
    cudaEvent_t begin{}, end{};
    check(cudaEventCreate(&begin));
    check(cudaEventCreate(&end));
    auto run = [&](int it) {
        a.sel = sel + (it % SELSETS) * TMAX * LSEL;
        kernel(nullptr, a);
    };
    for (int i = 0; i < 12; ++i) {
        run(i);
    }
    check(cudaEventRecord(begin));
    for (int i = 0; i < n; ++i) {
        run(i);
    }
    check(cudaEventRecord(end));
    check(cudaEventSynchronize(end));
    float ms = 0;
    check(cudaEventElapsedTime(&ms, begin, end));
    check(cudaEventDestroy(begin));
    check(cudaEventDestroy(end));
    return ms * 1000 / n;
}

}  // namespace

int main() {
    try {
        cudaDeviceProp prop{};
        check(cudaGetDeviceProperties(&prop, 0));
        std::printf("%s (SM %d.%d)\n", prop.name, prop.major, prop.minor);
        const size_t matrix = (size_t) E * F;
        const size_t acts = (size_t) TMAX * K * LDA;
        // The split and merged descriptors deliberately share an allocation, differing only in stride.
        std::vector<uint16_t> hweights(2 * NE * matrix);
        for (auto & w : hweights) {
            const uint32_t r = rand32();
            w = ((r >> 16) & 0x8000u) | ((114 + r % 8) << 7) | ((r >> 8) & 127u);
        }
        buffer<uint16_t> weights(hweights.size());
        weights.put(hweights);
        std::vector<float> hcur(TMAX * LDX);
        for (auto & x : hcur) {
            x = ((int) (rand32() % 4096) - 2048) / 2048.0f;
        }
        buffer<float> cur(hcur.size()), act(acts), aux((size_t) TMAX * K * E);
        cur.put(hcur);
        std::vector<int32_t> hsel(SELSETS * TMAX * LSEL, 0);
        for (int b = 0; b < SELSETS; ++b) {
            for (int t = 0; t < TMAX; ++t) {
                for (int j = 0; j < K; ++j) {
                    hsel[(b * TMAX + t) * LSEL + j] = (b * K + t * 5 + j) % NE;
                }
            }
        }
        buffer<int32_t> sel(hsel.size());
        sel.put(hsel);
        std::vector<const uint8_t *> hdown(NE, reinterpret_cast<const uint8_t *>(weights.p));
        hdown[2] = nullptr;
        buffer<const uint8_t *> experts(hdown.size());
        experts.put(hdown);

        q4a_moe a{};
        a.gate = weight(weights.p, E, F);
        a.up = weight(weights.p + matrix, E, F);
        a.gate.expert_stride *= 2;
        a.up.expert_stride *= 2;
        a.down = weight(weights.p, F, E); // only residency is consulted by gate/up
        a.cur = cur.p;
        a.ldx = LDX;
        a.sel = sel.p;
        a.lsel = LSEL;
        a.k0 = a.k_il = a.lwt = K;
        a.wts = a.sh = a.lane = a.out = aux.p;
        a.ldlane = a.ldh = a.ldo = E;
        a.act = act.p;
        a.lda = LDA;
        a.n_ff = F;
        a.n_embd = E;
        a.n_expert = NE;
        const std::vector<float> sentinel(acts, -42.0f);
        for (bool merged : {false, true}) {
            auto b = a;
            if (merged) {
                b.gate = b.up = {};
                b.gate_up = weight(weights.p, E, 2 * F);
            }
            for (bool sparse : {false, true}) {
                b.down.experts = sparse ? experts.p : nullptr;
                b.k_il = sparse ? K - 2 : K;
                for (int t : {1, 2, 3, 5, 8}) {
                    b.T = t;
                    if (!q4g_moef_bf16_up_supported(b)) {
                        throw std::runtime_error("valid BF16 shape rejected");
                    }
                    act.put(sentinel);
                    q4g_moe_up(nullptr, b);
                    const auto canonical = act.get(acts);
                    act.put(sentinel);
                    q4g_moef_bf16_up(nullptr, b);
                    const auto fast = act.get(acts);
                    if (std::memcmp(canonical.data(), fast.data(), acts * sizeof(float))) {
                        std::fprintf(stderr, "different BF16 gate/up results: T=%d merged=%d sparse=%d\n", t, merged, sparse);
                        return 1;
                    }
                }
            }
        }
        std::puts("20 cases, bit-identical (split/merged, resident/sparse, padded strides).");
        for (int t : {1, 2, 3, 5, 8}) {
            a.T = t;
            float old = time_us(q4g_moe_up, a, sel.p);
            float fast = time_us(q4g_moef_bf16_up, a, sel.p);
            fast = std::min(fast, time_us(q4g_moef_bf16_up, a, sel.p));
            old = std::min(old, time_us(q4g_moe_up, a, sel.p));
            std::printf("T=%d canonical %.2f us, vectorised %.2f us, %.3fx\n", t, old, fast, old / fast);
        }
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 2;
    }
}
