// Project Maya - qwen4moe
// CUDA regression / microbench for BF16 routed down and the two slot folds. Link as q4_real_bf16_up.cu.
#include "gpu/q4k_moe.h"
#include "gpu/q4k_moefast.h"

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {

constexpr int E = 2048, F = 512, K = 8, NE = 32, TMAX = 64;
constexpr int LDA = F + 4, LDOUT = E + 7, LDLANE = E + 3, LS = K + 1;

void check(cudaError_t s) { if (s != cudaSuccess) throw std::runtime_error(cudaGetErrorString(s)); }

template <typename T> struct buffer {
    T * p = nullptr;
    explicit buffer(size_t n) { check(cudaMalloc((void **) &p, n * sizeof(T))); }
    buffer(const buffer &) = delete;
    ~buffer() { cudaFree(p); }
    void put(const std::vector<T> & v) { check(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<T> get(size_t n) {
        std::vector<T> v(n);
        check(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};

uint32_t rand32() {
    static uint32_t r = 0x9e3779b9u;
    r ^= r << 13; r ^= r >> 17; r ^= r << 5;
    return r;
}

template<class Fn> float time_us(Fn f) {
    constexpr int n = 30;
    cudaEvent_t a{}, b{};
    check(cudaEventCreate(&a)); check(cudaEventCreate(&b));
    for (int i = 0; i < 6; ++i) f();
    check(cudaEventRecord(a));
    for (int i = 0; i < n; ++i) f();
    check(cudaEventRecord(b)); check(cudaEventSynchronize(b));
    float ms = 0.0f;
    check(cudaEventElapsedTime(&ms, a, b));
    check(cudaEventDestroy(a)); check(cudaEventDestroy(b));
    return ms * 1000 / n;
}

}  // namespace

int main() {
    try {
        const size_t matrix = (size_t) E * F;
        buffer<uint16_t> w(NE * matrix);
        std::vector<uint16_t> hw(NE * matrix);
        for (auto & v : hw) {
            const uint32_t r = rand32();
            v = ((r >> 16) & 0x8000u) | ((114 + r % 8) << 7) | ((r >> 8) & 127u);
        }
        w.put(hw);
        buffer<float> act(TMAX*K*LDA), lane(TMAX*K*LDLANE), sh(TMAX*LDOUT), out(TMAX*LDOUT), ws(TMAX*LS);
        buffer<int32_t> sel(TMAX*K);
        std::vector<float> hact(TMAX*K*LDA), hsh(TMAX*LDOUT), hws(TMAX*LS);
        auto val = [] { return ((int) (rand32()%8192)-4096) / 1024.0f; };
        for (auto & v : hact) v = val();
        for (auto & v : hsh) v = val();
        for (auto & v : hws) v = (0.25f + val()*0.02f);
        act.put(hact); sh.put(hsh); ws.put(hws);
        std::vector<int32_t> hs(TMAX*K);
        for (int t = 0; t < TMAX; ++t) for (int j = 0; j < K; ++j) hs[t*K+j] = (5*t+j) % NE;
        sel.put(hs);
        const uint64_t stride = matrix*sizeof(uint16_t);
        q4a_moe a{};
        a.gate = a.up = {reinterpret_cast<const uint8_t *>(w.p),nullptr,E*2,stride,q4::T_BF16,E,F};
        a.down = {reinterpret_cast<const uint8_t *>(w.p),nullptr,F*2,stride,q4::T_BF16,F,E};
        a.n_ff = F; a.n_embd = E; a.cur = act.p; a.ldx = E;  // the down kernels do not read cur
        a.n_expert = NE; a.act = act.p; a.lda = LDA; a.sel = sel.p; a.lsel = K; a.k0 = K;
        a.wts = ws.p; a.lwt = LS; a.sh = sh.p; a.ldh = LDOUT;
        a.lane = lane.p; a.ldlane = LDLANE; a.out = out.p; a.ldo = LDOUT;
        q4a_moevf g{};
        g.mm.w = a.down; g.sel = a.sel; g.lsel = a.lsel; g.k0 = K;
        g.wts = a.wts; g.lwt = a.lwt; g.sh = a.sh; g.ldsh = a.ldh;
        g.src = a.act; g.ldq = a.lda; g.lane = a.lane; g.ldlane = a.ldlane; g.y = a.out; g.ldy = a.ldo;
        const std::vector<float> sentinel(TMAX*LDOUT,-42.0f);
        for (int t : {1,2,3,8,17,33,64}) for (int k : {K-2,K}) {
            a.T = g.mm.T = t; a.k_il = g.k_il = k;
            for (bool fused : {false,true}) {
                if (fused && t>8) continue;
                auto ref = [&] { if (fused) q4g_moevf_down(nullptr,g,1); else q4g_moe_down(nullptr,a); };
                auto fast = [&] { q4g_moef_bf16_down(nullptr,a,fused); };
                out.put(sentinel); ref(); const auto old = out.get(sentinel.size());
                out.put(sentinel); fast(); const auto now = out.get(sentinel.size());
                if (std::memcmp(old.data(),now.data(),old.size()*sizeof(float))) {
                    std::fprintf(stderr,"down mismatch T=%d slots=%d fused=%d\n",t,k,fused);
                    return 1;
                }
                if (k==K && (fused || t>8)) {
                    const float old_us=time_us(ref), new_us=time_us(fast);
                    std::printf("T=%d fused=%d exact, %.2f -> %.2f us (%.2fx)\n",t,fused,old_us,new_us,old_us/new_us);
                }
            }
        }
        auto sparse=a; sparse.down.experts = reinterpret_cast<const uint8_t * const *>(sel.p);
        if (q4g_moef_bf16_down_supported(sparse)) throw std::runtime_error("sparse weights accepted");
    } catch (const std::exception & e) {
        std::fprintf(stderr,"%s\n",e.what());
        return 2;
    }
}
