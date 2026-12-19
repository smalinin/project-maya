// Project Maya - qwen4moe
//
// gpu/q4g_moefast.cu - CUDA / HIP / emulation launchers for fused routed-expert gate+up+SwiGLU (gpu/q4k_moefast.h).
//
#include "q4k_moefast.h"
#include "q4k_moe.h"

template <int NT, uint32_t TYPE, int P>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_moevf_gu_swiglu_entry(const q4a_moevf g, const q4_wdesc up) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moevf_gu_swiglu<NT, TYPE, P>(q4_item(), lds, g, up);
}

#if defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)
template <int NT, uint32_t TYPE, int P>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_moevf_gu_swiglu_cu_entry(const q4a_moevf g, const q4_wdesc up) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moevf_gu_swiglu_cu<NT, TYPE, P>(q4_item(), lds, g, up);
}

template <int NT, uint32_t TYPE, int P>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_moevf_down_cu_entry(const q4a_moevf g) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moevf_down_cu<NT, TYPE, P>(q4_item(), lds, g);
}

template <int NT, uint32_t TYPE, int P>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_moevf_down_k8_entry(const q4a_moevf g) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moevf_down_k8<NT, TYPE, P>(q4_item(), lds, g);
}
#endif

void q4g_moef_gu_swiglu(q4g_stream_t s, const q4a_moevf & g, const q4_wdesc & up, int prec) {
#if defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)
    if (q4g_moef_cu_align_ok(g.mm.w.type, g.mm.w.row_bytes)) {
        q4f_moe_check(g, prec, "moevf_rows", false);
        const unsigned gx = (unsigned) ((g.mm.w.n_out + 7) / 8);
        const unsigned gy = (unsigned) (g.mm.T * g.k_il);
        void (*k)(const q4a_moevf, const q4_wdesc) = nullptr;
        switch (g.mm.w.type) {
#define Q4_CASE(T)                                                                                                      \
    case q4::T_##T:                                                                                                     \
        k = prec == 2 ? &q4k_moevf_gu_swiglu_cu_entry<q4k_moef_gu_cu_nt, q4::T_##T, 2>                                  \
                      : &q4k_moevf_gu_swiglu_cu_entry<q4k_moef_gu_cu_nt, q4::T_##T, 1>;                                 \
        break;
            Q4_MOEF_TYPES(Q4_CASE) Q4_MOEF_EXTRA_TYPES(Q4_CASE) Q4_MOEF_WIDE_TYPES(Q4_CASE)
#undef Q4_CASE
            default: throw q4::error("q4g_moef_gu_swiglu: unsupported type");
        }
        Q4_LAUNCH(k, dim3(gx, gy, 1u), dim3((unsigned) q4k_moef_gu_cu_nt), 0u, s, g, up);
        Q4G_CHECK(Q4G(GetLastError)());
        return;
    }
#endif
    q4f_moe_check(g, prec, "moevf_rows");
    const unsigned gx  = (unsigned) ((g.mm.w.n_out + 15) / 16);
    const unsigned gy  = (unsigned) (g.mm.T * g.k_il);
    const size_t   lds = (size_t) q4f_moe_lds(g.mm.w.row_bytes);
    void (*k)(const q4a_moevf, const q4_wdesc) = nullptr;
    switch (g.mm.w.type) {
#define Q4_CASE(T)                                                                                                      case q4::T_##T:                                                                                                         k = prec == 2 ? &q4k_moevf_gu_swiglu_entry<Q4_GEMV_NT, q4::T_##T, 2>                                                              : &q4k_moevf_gu_swiglu_entry<Q4_GEMV_NT, q4::T_##T, 1>;                                               break;
        Q4_MOEF_TYPES(Q4_CASE) Q4_MOEF_EXTRA_TYPES(Q4_CASE)
#undef Q4_CASE
        default: throw q4::error("q4g_moef_gu_swiglu: unsupported type");
    }
    Q4_LAUNCH(k, dim3(gx, gy, 1u), dim3((unsigned) Q4_GEMV_NT), lds, s, g, up);
    Q4G_CHECK(Q4G(GetLastError)());
}


bool q4g_moef_down_cu_supported(uint32_t type, uint64_t row_bytes, bool wide) {
#if defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)
    if (!q4f_has(type) || !q4g_moef_cu_align_ok(type, row_bytes)) {
        return false;
    }
    switch (type) {
#define Q4_CASE(T) case q4::T_##T: return true;
        Q4_MOEF_TYPES(Q4_CASE) Q4_MOEF_EXTRA_TYPES(Q4_CASE)
#undef Q4_CASE
#define Q4_CASE(T) case q4::T_##T: return wide;
        Q4_MOEF_WIDE_TYPES(Q4_CASE)
#undef Q4_CASE
        default: return false;
    }
#else
    (void) type;
    (void) row_bytes;
    (void) wide;
    return false;
#endif
}

void q4g_moef_down_cu(q4g_stream_t s, const q4a_moevf & g, int prec) {
#if defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)
    q4f_moe_check(g, prec, "moevf_down", false);
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    if (g.k_il == 8 && (g.mm.w.type == q4::T_Q6_K || g.mm.w.type == q4::T_Q5_K || g.mm.w.type == q4::T_Q4_K ||
                        g.mm.w.type == q4::T_Q8_0)) {
        void (*k8)(const q4a_moevf) = nullptr;
        switch (g.mm.w.type) {
            case q4::T_Q4_K: k8 = prec == 2 ? &q4k_moevf_down_k8_entry<128, q4::T_Q4_K, 2> : &q4k_moevf_down_k8_entry<128, q4::T_Q4_K, 1>; break;
            case q4::T_Q5_K: k8 = prec == 2 ? &q4k_moevf_down_k8_entry<128, q4::T_Q5_K, 2> : &q4k_moevf_down_k8_entry<128, q4::T_Q5_K, 1>; break;
            case q4::T_Q6_K: k8 = prec == 2 ? &q4k_moevf_down_k8_entry<128, q4::T_Q6_K, 2> : &q4k_moevf_down_k8_entry<128, q4::T_Q6_K, 1>; break;
            case q4::T_Q8_0: k8 = prec == 2 ? &q4k_moevf_down_k8_entry<128, q4::T_Q8_0, 2> : &q4k_moevf_down_k8_entry<128, q4::T_Q8_0, 1>; break;
            default: break;
        }
        if (k8 != nullptr) {
            Q4_LAUNCH(k8, dim3((unsigned) g.mm.w.n_out, (unsigned) g.mm.T, 1u), dim3(128u), 8u * sizeof(float), s, g);
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
    }
#endif
    const unsigned gx = (unsigned) ((g.mm.w.n_out + 3) / 4);
    const unsigned gy = (unsigned) g.mm.T;
    void (*k)(const q4a_moevf) = nullptr;
    switch (g.mm.w.type) {
#define Q4_CASE(T)                                                                                                      \
    case q4::T_##T:                                                                                                     \
        k = prec == 2 ? &q4k_moevf_down_cu_entry<q4k_moef_down_cu_nt, q4::T_##T, 2>                                     \
                      : &q4k_moevf_down_cu_entry<q4k_moef_down_cu_nt, q4::T_##T, 1>;                                    \
        break;
        Q4_MOEF_TYPES(Q4_CASE) Q4_MOEF_EXTRA_TYPES(Q4_CASE) Q4_MOEF_WIDE_TYPES(Q4_CASE)
#undef Q4_CASE
        default: throw q4::error("q4g_moef_down_cu: unsupported type");
    }
    Q4_LAUNCH(k, dim3(gx, gy, 1u), dim3((unsigned) q4k_moef_down_cu_nt), 0u, s, g);
    Q4G_CHECK(Q4G(GetLastError)());
#else
    (void) s; (void) g; (void) prec;
#endif
}

template <int G32>
__global__ void Q4_LAUNCH_BOUNDS(Q4_GEMV_NT) q4k_moef_q4k_up_entry(const q4a_moe a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moef_q4k_up<G32>(q4_item(), lds, a);
}

template <int G32>
__global__ void Q4_LAUNCH_BOUNDS(Q4_GEMV_NT) q4k_moef_q4k_down_entry(const q4a_moe a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moef_q4k_down<G32>(q4_item(), lds, a);
}

void q4g_moef_q4k_up(q4g_stream_t s, const q4a_moe & a) {
    const int      nb  = a.n_embd / 256;
    const int      g32 = nb >= 4 ? 4 : (nb >= 2 ? 2 : 1);
    const int      rpb = 8 / g32;
    const unsigned gx  = (unsigned) ((a.n_ff + rpb - 1) / rpb);
    const unsigned gy  = (unsigned) (a.T * a.k_il);
    const size_t   lds = 32u * sizeof(float);
    auto *         k   = g32 == 1 ? &q4k_moef_q4k_up_entry<1>
                       : g32 == 2 ? &q4k_moef_q4k_up_entry<2>
                                  : &q4k_moef_q4k_up_entry<4>;
    Q4_LAUNCH(k, dim3(gx, gy, 1u), dim3((unsigned) Q4_GEMV_NT), lds, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_moef_q4k_down(q4g_stream_t s, const q4a_moe & a) {
    const int      nb  = a.n_ff / 256;
    const int      g32 = nb >= 4 ? 4 : (nb >= 2 ? 2 : 1);
    const int      rpb = 8 / g32;
    const unsigned gx  = (unsigned) ((a.n_embd + rpb - 1) / rpb);
    const unsigned gy  = (unsigned) a.T;
    const size_t   lds = 16u * sizeof(float);
    auto *         k   = g32 == 1 ? &q4k_moef_q4k_down_entry<1>
                       : g32 == 2 ? &q4k_moef_q4k_down_entry<2>
                                  : &q4k_moef_q4k_down_entry<4>;
    Q4_LAUNCH(k, dim3(gx, gy, 1u), dim3((unsigned) Q4_GEMV_NT), lds, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

#if defined(Q4_GPU_CUDA)
// Keep the canonical q4m_up_rows reduction order: each lane owns contiguous 32-value segments.
// Read the BF16 weights in aligned 128-bit loads, and stage only the FP32 input, once for both projections.
// Keeping the 4 KiB weight rows out of shared memory avoids the 16 KiB staging limit of the generic fast path.
constexpr int q4m_bf16_nt = 128;
constexpr int q4m_bf16_n_in = 2048;

__device__ __forceinline__ void q4m_bf16_pair(uint32_t gw, uint32_t uw, float x0, float x1, float & gate, float & up) {
    gate = q4x_fma(q4_as_f32(gw << 16), x0, gate);
    up   = q4x_fma(q4_as_f32(uw << 16), x0, up);
    gate = q4x_fma(q4_as_f32(gw & 0xffff0000u), x1, gate);
    up   = q4x_fma(q4_as_f32(uw & 0xffff0000u), x1, up);
}

__global__ void Q4_LAUNCH_BOUNDS(q4m_bf16_nt) q4k_moe_bf16_up_entry(const q4a_moe a) {
    const int t = blockIdx.z, j = blockIdx.y;
    const int expert = a.sel[(int64_t) t * a.lsel + j];
    if (expert < 0 || expert >= a.n_expert || !q4m_expert_live(a.down, expert)) {
        return;
    }
    constexpr int rows = q4m_bf16_nt / 16;
    const int row = blockIdx.x * rows + threadIdx.x / 16;
    const int lane = threadIdx.x % 16;
    const bool merged = a.gate_up.data != nullptr; // the supported path uses contiguous weights only
    const q4_wdesc & wg = merged ? a.gate_up : a.gate;
    const q4_wdesc & wu = merged ? a.gate_up : a.up;
    const uint4 * g = reinterpret_cast<const uint4 *>(q4d_expert(wg, expert) + (uint64_t) row * wg.row_bytes);
    const uint4 * u = reinterpret_cast<const uint4 *>(q4d_expert(wu, expert) +
                                                     (uint64_t) (merged ? row + a.n_ff : row) * wu.row_bytes);

    __shared__ float xs[q4m_bf16_n_in];
    const float * input = a.cur + (int64_t) t * a.ldx;
    for (int i = threadIdx.x; i < q4m_bf16_n_in; i += q4m_bf16_nt) {
        // The 16 lanes read the same offset in their own segment; XOR makes those 16 banks distinct.
        xs[i ^ ((i >> 5) & 15)] = input[i];
    }
    __syncthreads();

    float gate = 0.0f, up = 0.0f;
    Q4_UNROLL
    for (int seg = lane; seg < q4m_bf16_n_in / 32; seg += 16) {
        const float * x = xs + 32 * seg;
        Q4_UNROLL
        for (int chunk = 0; chunk < 4; ++chunk) {
            const uint4 wg8 = g[seg * 4 + chunk];
            const uint4 wu8 = u[seg * 4 + chunk];
            const int c = chunk * 8;
            q4m_bf16_pair(wg8.x, wu8.x, x[(c + 0) ^ lane], x[(c + 1) ^ lane], gate, up);
            q4m_bf16_pair(wg8.y, wu8.y, x[(c + 2) ^ lane], x[(c + 3) ^ lane], gate, up);
            q4m_bf16_pair(wg8.z, wu8.z, x[(c + 4) ^ lane], x[(c + 5) ^ lane], gate, up);
            q4m_bf16_pair(wg8.w, wu8.w, x[(c + 6) ^ lane], x[(c + 7) ^ lane], gate, up);
        }
    }
    gate = q4_sum16(q4_item(), gate);
    up   = q4_sum16(q4_item(), up);
    if (lane == 0) {
        a.act[((int64_t) t * a.k0 + j) * a.lda + row] = q4x_silu(gate) * up;
    }
}

void q4g_moef_bf16_up(q4g_stream_t s, const q4a_moe & a) {
    q4a_check_moe(a);
    if (!q4g_moef_bf16_up_supported(a)) {
        throw q4::error("q4g_moef_bf16_up: unsupported shape or weight layout");
    }
    constexpr int rows = q4m_bf16_nt / 16;
    Q4_LAUNCH(q4k_moe_bf16_up_entry, dim3(a.n_ff / rows, a.k_il, a.T), dim3(q4m_bf16_nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

// Compute each routed slot independently instead of staging one expert tile after another. Each lane owns one
// 32-value segment of the 512-value BF16 row, just as in the canonical and fast down dots.
constexpr int q4m_bf16_down_k = 512;
__global__ void Q4_LAUNCH_BOUNDS(q4m_bf16_nt) q4k_moe_bf16_down_slots_entry(const q4a_moe a) {
    const int t = blockIdx.z, j = blockIdx.y, tid = threadIdx.x;
    const int slot = t * a.k0 + j;
    const int sel = a.sel[(int64_t) t * a.lsel + j];
    const int expert = sel >= 0 ? sel : 0;  // the fast decode body's negative-slot convention
    const int row = blockIdx.x * (q4m_bf16_nt / 16) + tid / 16;
    const int lane = tid % 16;
    float * const dst = a.lane + (int64_t) slot * a.ldlane + row;
    if (expert >= a.n_expert) {
        if (lane == 0) *dst = 0.0f;
        return;
    }
    const float * input = a.act + (int64_t) slot * a.lda;
    __shared__ float xs[q4m_bf16_down_k];
    Q4_UNROLL
    for (int k = tid; k < q4m_bf16_down_k; k += q4m_bf16_nt) {
        xs[k ^ (k / 32)] = input[k];
    }
    __syncthreads();
    const uint4 * w = reinterpret_cast<const uint4 *>(q4d_expert(a.down, expert) + (uint64_t) row * a.down.row_bytes);
    const float * x = xs + 32 * lane;
    float acc = 0.0f;
    Q4_UNROLL
    for (int chunk = 0; chunk < 4; ++chunk) {
        const uint4 pack = w[4 * lane + chunk];
        const uint32_t pairs[4] = {pack.x, pack.y, pack.z, pack.w};
        Q4_UNROLL
        for (int p = 0; p < 4; ++p) {
            const int k = 8 * chunk + 2 * p;
            acc = q4_fma(q4_as_f32(pairs[p] << 16), x[k ^ lane], acc);
            acc = q4_fma(q4_as_f32(pairs[p] & 0xffff0000u), x[(k + 1) ^ lane], acc);
        }
    }
    acc = q4_sum16(q4_item(), acc);
    if (lane == 0) *dst = acc;
}

template <bool FUSED_SUM>
__global__ void Q4_LAUNCH_BOUNDS(q4m_bf16_nt) q4k_moe_bf16_down_sum_entry(const q4a_moe a) {
    const int r = blockIdx.x * q4m_bf16_nt + threadIdx.x, t = blockIdx.y;
    float sum = 0.0f;
    for (int j = 0; j < a.k_il; ++j) {
        const float d = a.lane[((int64_t) t * a.k0 + j) * a.ldlane + r];
        const float w = a.wts[(int64_t) t * a.lwt + j];
        if constexpr (FUSED_SUM) {
            sum = q4_fma(w, d, sum);       // fast decode's slot fold
        } else {
            const float v = d * w;
            sum = j == 0 ? v : sum + v;   // canonical grouped prefill's slot fold
        }
    }
    a.out[(int64_t) t * a.ldo + r] = sum + a.sh[(int64_t) t * a.ldh + r];
}

void q4g_moef_bf16_down(q4g_stream_t s, const q4a_moe & a, bool fused_sum) {
    q4a_check_moe(a);
    if (!q4g_moef_bf16_down_supported(a)) {
        throw q4::error("q4g_moef_bf16_down: unsupported shape or weight layout");
    }
    Q4_LAUNCH(q4k_moe_bf16_down_slots_entry, dim3(a.n_embd / (q4m_bf16_nt / 16), a.k_il, a.T),
              dim3(q4m_bf16_nt), 0, s, a);
    auto * sum = fused_sum ? &q4k_moe_bf16_down_sum_entry<true> : &q4k_moe_bf16_down_sum_entry<false>;
    Q4_LAUNCH(sum, dim3(a.n_embd / q4m_bf16_nt, a.T), dim3(q4m_bf16_nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

// A lane owns the same 32-value segments as the canonical expert dot. Each distinct
// IQ4 code maps to its own shared-memory bank, including when lanes request different
// entries. Loading the packed nibbles once serves both halves of the segment.
static __device__ __forceinline__ float q4m_iq4xs_segment(const uint8_t * block, int group,
                                                          const float * x, const float * levels, int swizzle, float acc) {
    const int high = (q4q_ld16(block + 2) >> (2 * group)) & 3;
    const int low  = (block[4 + group / 2] >> (4 * (group % 2))) & 15;
    const float scale = q4f_h16(block) * (float) (16 * high + low - 32);
    const uint8_t * q = block + 8 + 16 * group;
    uint32_t bits[4];
    Q4_UNROLL
    for (int i = 0; i < 4; ++i) {
        bits[i] = q4q_ld32(q + 4 * i);
    }
    Q4_UNROLL
    for (int i = 0; i < 32; ++i) {
        const int shift = 8 * (i % 4) + 4 * (i / 16);
        const int code = (bits[(i % 16) / 4] >> shift) & 15;
        acc = q4_fma(scale * levels[code], x[i ^ swizzle], acc);
    }
    return acc;
}

static constexpr int q4m_iq4xs_nt = 128;

__global__ void Q4_LAUNCH_BOUNDS(q4m_iq4xs_nt) q4k_moe_iq4xs_up_entry(const q4a_moe a) {
    const int t = blockIdx.z, j = blockIdx.y;
    const int e = a.sel[(int64_t) t * a.lsel + j];
    if (e < 0 || (a.down.experts != nullptr && a.down.experts[e] == nullptr)) {
        return;
    }
    constexpr int rows = q4m_iq4xs_nt / 16;
    constexpr int rb = 8 * q4d<q4::T_IQ4_XS>::BYTES;
    __shared__ float xs[2048];
    __shared__ uint4 gates[rows * rb / 16], ups[rows * rb / 16];
    const float * input = a.cur + (int64_t) t * a.ldx;
    const uint64_t offset = (uint64_t) blockIdx.x * rows * rb;
    const uint4 * gate_tile = reinterpret_cast<const uint4 *>(q4d_expert(a.gate, e) + offset);
    const uint4 * up_tile = reinterpret_cast<const uint4 *>(q4d_expert(a.up, e) + offset);
    for (int i = threadIdx.x; i < 2048; i += q4m_iq4xs_nt) {
        xs[i ^ ((i >> 5) & 15)] = input[i];
    }
    for (int i = threadIdx.x; i < rows * rb / 16; i += q4m_iq4xs_nt) {
        gates[i] = gate_tile[i];
        ups[i] = up_tile[i];
    }
    __shared__ float levels[16];
    if (threadIdx.x < 16) {
        levels[threadIdx.x] = (float) kvalues_iq4nl[threadIdx.x];
    }
    __syncthreads();
    const int row = blockIdx.x * (q4m_iq4xs_nt / 16) + threadIdx.x / 16;
    const int lane = threadIdx.x % 16;
    float gate = 0.0f, up = 0.0f;
    const uint8_t * g = reinterpret_cast<const uint8_t *>(gates) + (threadIdx.x / 16) * rb;
    const uint8_t * u = reinterpret_cast<const uint8_t *>(ups) + (threadIdx.x / 16) * rb;
    Q4_UNROLL
    for (int seg = lane; seg < 64; seg += 16) {
        const int off = (seg / 8) * q4d<q4::T_IQ4_XS>::BYTES;
        gate = q4m_iq4xs_segment(g + off, seg % 8, xs + 32 * seg, levels, lane, gate);
        up   = q4m_iq4xs_segment(u + off, seg % 8, xs + 32 * seg, levels, lane, up);
    }
    gate = q4_sum16(q4_item(), gate);
    up   = q4_sum16(q4_item(), up);
    if (lane == 0) {
        a.act[((int64_t) t * a.k0 + j) * a.lda + row] = q4x_silu(gate) * up;
    }
}

void q4g_moef_iq4xs_up(q4g_stream_t s, const q4a_moe & a) {
    q4a_check_moe(a);
    constexpr int rows = q4m_iq4xs_nt / 16;
    Q4_LAUNCH(q4k_moe_iq4xs_up_entry, dim3(a.n_ff / rows, a.k_il, a.T),
              dim3(q4m_iq4xs_nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}
#endif

void q4g_moef_check() {
#if defined(Q4_GPU_CUDA)
    q4g_check_kernel(&q4k_moe_bf16_up_entry, q4m_bf16_nt, "q4k_moe_bf16_up");
    q4g_check_kernel(&q4k_moe_bf16_down_slots_entry, q4m_bf16_nt, "q4k_moe_bf16_down_slots");
    q4g_check_kernel(&q4k_moe_bf16_down_sum_entry<true>, q4m_bf16_nt, "q4k_moe_bf16_down_sum<true>");
    q4g_check_kernel(&q4k_moe_bf16_down_sum_entry<false>, q4m_bf16_nt, "q4k_moe_bf16_down_sum<false>");
    q4g_check_kernel(&q4k_moe_iq4xs_up_entry, q4m_iq4xs_nt, "q4k_moe_iq4xs_up");
#endif
#define Q4_CASE(T)                                                                                                      \
    q4g_check_kernel(&q4k_moevf_gu_swiglu_entry<Q4_GEMV_NT, q4::T_##T, 1>, Q4_GEMV_NT,                                  \
                     "q4k_moevf_gu_swiglu<256, " #T ", 1>");                                                            \
    q4g_check_kernel(&q4k_moevf_gu_swiglu_entry<Q4_GEMV_NT, q4::T_##T, 2>, Q4_GEMV_NT,                                  \
                     "q4k_moevf_gu_swiglu<256, " #T ", 2>");
    Q4_MOEF_TYPES(Q4_CASE) Q4_MOEF_EXTRA_TYPES(Q4_CASE)
#undef Q4_CASE
    q4g_check_kernel(&q4k_moef_q4k_up_entry<1>, Q4_GEMV_NT, "q4k_moef_q4k_up<1>");
    q4g_check_kernel(&q4k_moef_q4k_up_entry<2>, Q4_GEMV_NT, "q4k_moef_q4k_up<2>");
    q4g_check_kernel(&q4k_moef_q4k_up_entry<4>, Q4_GEMV_NT, "q4k_moef_q4k_up<4>");
    q4g_check_kernel(&q4k_moef_q4k_down_entry<1>, Q4_GEMV_NT, "q4k_moef_q4k_down<1>");
    q4g_check_kernel(&q4k_moef_q4k_down_entry<2>, Q4_GEMV_NT, "q4k_moef_q4k_down<2>");
    q4g_check_kernel(&q4k_moef_q4k_down_entry<4>, Q4_GEMV_NT, "q4k_moef_q4k_down<4>");
#if defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)
#define Q4_CASE_CU(T)                                                                                                   \
    q4g_check_kernel(&q4k_moevf_gu_swiglu_cu_entry<q4k_moef_gu_cu_nt, q4::T_##T, 1>, q4k_moef_gu_cu_nt,                 \
                     "q4k_moevf_gu_swiglu_cu<128, " #T ", 1>");                                                         \
    q4g_check_kernel(&q4k_moevf_gu_swiglu_cu_entry<q4k_moef_gu_cu_nt, q4::T_##T, 2>, q4k_moef_gu_cu_nt,                 \
                     "q4k_moevf_gu_swiglu_cu<128, " #T ", 2>");                                                         \
    q4g_check_kernel(&q4k_moevf_down_cu_entry<q4k_moef_down_cu_nt, q4::T_##T, 1>, q4k_moef_down_cu_nt,                  \
                     "q4k_moevf_down_cu<64, " #T ", 1>");                                                               \
    q4g_check_kernel(&q4k_moevf_down_cu_entry<q4k_moef_down_cu_nt, q4::T_##T, 2>, q4k_moef_down_cu_nt,                  \
                     "q4k_moevf_down_cu<64, " #T ", 2>");
    Q4_MOEF_TYPES(Q4_CASE_CU) Q4_MOEF_EXTRA_TYPES(Q4_CASE_CU) Q4_MOEF_WIDE_TYPES(Q4_CASE_CU)
#undef Q4_CASE_CU
#endif
}
