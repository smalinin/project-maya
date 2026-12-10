// Project Maya - qwen4moe
// CUDA regression / microbench for the GDN BF16 projections. Link as q4_real_bf16_head.cu.
#include "gpu/q4k_bf16_gdn.h"
#include "gpu/q4k_gemvx.h"

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template <typename T> struct buffer {
    T * p = nullptr;
    explicit buffer(size_t n) { check(cudaMalloc((void **) &p, n * sizeof(T))); }
    buffer(const buffer &) = delete;
    ~buffer() { cudaFree(p); }
};

__global__ void init_weights(uint16_t * out, uint64_t n) {
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        uint32_t r = (uint32_t) i * 0x9e3779b9u;
        r ^= r >> 17;
        r *= 0x85ebca6bu;
        out[i] = ((r >> 16) & 0x8000u) | ((114 + r % 8) << 7) | ((r >> 8) & 127u);
    }
}

void compare_shape(int n, int m) {
    constexpr int n_mats = 8, max_t = 3;
    const int ldx = n + 4, ldy = m + 7;
    const uint64_t matrix = (uint64_t) n * m;
    buffer<uint16_t> w(n_mats * matrix);
    buffer<float> x(max_t * ldx), y(max_t * ldy);
    init_weights<<<1024, 256>>>(w.p, n_mats * matrix);
    check(cudaGetLastError());
    std::vector<float> hx(max_t * ldx), ref(max_t * ldy), now(max_t * ldy);
    uint32_t r = 1234567u;
    for (auto & v : hx) {
        r ^= r << 13;
        r ^= r >> 17;
        r ^= r << 5;
        v = ((int) (r & 4095u) - 2048) / 2048.0f;
    }
    check(cudaMemcpy(x.p, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));
    q4a_mm a{};
    a.w.type = q4::T_BF16;
    a.w.row_bytes = (uint64_t) n * sizeof(uint16_t);
    a.w.n_in = n;
    a.w.n_out = m;
    a.x = x.p;
    a.ldx = ldx;
    a.y = y.p;
    a.ldy = ldy;
    auto run = [&](bool fast, int i) {
        a.w.data = reinterpret_cast<const uint8_t *>(w.p + matrix * (i % n_mats));
        if (fast) q4g_bf16_gdn(nullptr, a);
        else q4g_gemv_exact(nullptr, a, 0, 0, true, 0);
    };
    auto timing = [&](bool fast) {
        constexpr int rounds = 80;
        cudaEvent_t b{}, e{};
        check(cudaEventCreate(&b)); check(cudaEventCreate(&e));
        for (int i = 0; i < n_mats; ++i) run(fast, i);
        check(cudaEventRecord(b));
        for (int i = 0; i < rounds; ++i) run(fast, i);
        check(cudaEventRecord(e)); check(cudaEventSynchronize(e));
        float ms = 0.0f;
        check(cudaEventElapsedTime(&ms, b, e));
        check(cudaEventDestroy(b)); check(cudaEventDestroy(e));
        return ms * 1000 / rounds;
    };
    for (a.T = 1; a.T <= max_t; ++a.T) {
        const auto plan = q4f_plan_of(a, q4_gemv_tc(a.T));
        if (plan.nck != 8 || plan.G != (n == 2048 ? 1 : 2)) throw std::runtime_error("unexpected old GEMV plan");
        const size_t bytes = (size_t) a.T * ldy * sizeof(float);
        check(cudaMemset(y.p, 0, bytes));
        run(false, 0);
        check(cudaMemcpy(ref.data(), y.p, bytes, cudaMemcpyDeviceToHost));
        check(cudaMemset(y.p, 0, bytes));
        run(true, 0);
        check(cudaMemcpy(now.data(), y.p, bytes, cudaMemcpyDeviceToHost));
        if (std::memcmp(ref.data(), now.data(), bytes)) throw std::runtime_error("different GDN BF16 logits");
        const float old_us = timing(false), new_us = timing(true);
        std::printf("%d x %d T=%d exact, %.2f -> %.2f us (%.2fx)\n", n, m, a.T, old_us, new_us, old_us / new_us);
    }
}

}  // namespace

int main() {
    try {
        compare_shape(2048, 12288);
        compare_shape(4096, 2048);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
