// Project Maya - qwen4moe
// CUDA regression / microbench for the wide BF16 output projection, against the generic fast GEMV.
// nvcc -O3 -std=c++17 -Isrc/qwen4moe tests/qwen4moe/gpu_real/q4_real_bf16_head.cu \
//   build/libq4_gpu.a build/libq4_core.a -lcudart -lpthread -ldl -o build/q4_real_bf16_head
#include "gpu/q4k_bf16_head.h"
#include "gpu/q4k_gemvf.h"

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {

constexpr int N = 2048, V = 248320, TMAX = 4, LDX = N + 4, LDY = V + 7;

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
};

__global__ void weights(uint16_t * out, uint64_t n) {
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        uint32_t r = (uint32_t) i * 0x9e3779b9u;
        r ^= r >> 17;
        r *= 0x85ebca6bu;
        out[i] = ((r >> 16) & 0x8000u) | ((114 + r % 8) << 7) | ((r >> 8) & 127u);
    }
}

void run(const q4a_mm & a, bool fast) {
    if (fast) {
        q4g_bf16_head(nullptr, a);
    } else {
        q4g_gemv_fast(nullptr, a, 1);
    }
}

float timing(const q4a_mm & a, bool fast) {
    constexpr int n = 20;
    cudaEvent_t begin{}, end{};
    check(cudaEventCreate(&begin));
    check(cudaEventCreate(&end));
    for (int i = 0; i < 5; ++i) run(a, fast);
    check(cudaEventRecord(begin));
    for (int i = 0; i < n; ++i) run(a, fast);
    check(cudaEventRecord(end));
    check(cudaEventSynchronize(end));
    float ms = 0;
    check(cudaEventElapsedTime(&ms, begin, end));
    check(cudaEventDestroy(begin));
    check(cudaEventDestroy(end));
    return ms / n;
}

}  // namespace

int main() {
    try {
        cudaDeviceProp prop{};
        check(cudaGetDeviceProperties(&prop, 0));
        std::printf("%s (SM %d.%d)\n", prop.name, prop.major, prop.minor);
        buffer<uint16_t> w((size_t) N * V);
        buffer<float> x(TMAX * LDX), y(TMAX * LDY);
        weights<<<1024, 256>>>(w.p, (uint64_t) N * V);
        check(cudaGetLastError());
        std::vector<float> hx(TMAX * LDX), ref(TMAX * LDY), now(TMAX * LDY);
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
        a.w.data = reinterpret_cast<const uint8_t *>(w.p);
        a.w.row_bytes = N * sizeof(uint16_t);
        a.w.n_in = N;
        a.w.n_out = V;
        a.x = x.p;
        a.ldx = LDX;
        a.y = y.p;
        a.ldy = LDY;
        for (a.T = 1; a.T <= TMAX; ++a.T) {
            if (!q4g_bf16_head_supported(a)) throw std::runtime_error("valid BF16 projection rejected");
            const size_t bytes = (size_t) a.T * LDY * sizeof(float);
            check(cudaMemset(y.p, 0, bytes));
            run(a, false);
            check(cudaMemcpy(ref.data(), y.p, bytes, cudaMemcpyDeviceToHost));
            check(cudaMemset(y.p, 0, bytes));
            run(a, true);
            check(cudaMemcpy(now.data(), y.p, bytes, cudaMemcpyDeviceToHost));
            if (std::memcmp(ref.data(), now.data(), bytes)) {
                std::fprintf(stderr, "BF16 logit mismatch at T=%d\n", a.T);
                return 1;
            }
            const float old_ms = timing(a, false), new_ms = timing(a, true);
            std::printf("T=%d exact, generic %.3f ms, wide BF16 %.3f ms, %.2fx\n", a.T, old_ms, new_ms, old_ms / new_ms);
        }
        if (q4g_bf16_head_supported(a)) throw std::runtime_error("invalid batch accepted");
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
