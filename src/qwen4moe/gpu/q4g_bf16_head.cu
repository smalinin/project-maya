// Project Maya - qwen4moe
#include "q4k_bf16_head.h"

#if defined(Q4_GPU_CUDA)
#include "q4k_gemv.h"

namespace {

constexpr int nt = 128;
constexpr int n_in = 2048;

// Reuse each aligned weight load across the pending token and the draft rows. For this shape the generic fast
// GEMV uses eight chunks with eight 32-element segments each and G = 1. Its high eight lanes stay zero; pack the
// eight active lanes of each output together, and visit segments l, l+8, ... in the same order as that plan.
// Only the FP32 activations go into shared memory. Swizzling the segment keeps the lanes on different banks.
template <int T>
__global__ void Q4_LAUNCH_BOUNDS(nt) q4k_bf16_head_entry(const q4a_mm a) {
    __shared__ float xs[T][n_in];
    const int tid = threadIdx.x;
    const int lane = tid % 8;
    const int row = blockIdx.x * (nt / 8) + tid / 8;
    Q4_UNROLL
    for (int t = 0; t < T; ++t) {
        for (int k = tid; k < n_in; k += nt) {
            xs[t][k ^ ((k / 32) & 7)] = a.x[(int64_t) t * a.ldx + k];
        }
    }
    __syncthreads();

    const uint4 * w = reinterpret_cast<const uint4 *>(a.w.data + (uint64_t) row * a.w.row_bytes);
    float acc[T] = {};
    Q4_UNROLL
    for (int seg = lane; seg < n_in / 32; seg += 8) {
        Q4_UNROLL
        for (int chunk = 0; chunk < 4; ++chunk) {
            const uint4 packed = w[4 * seg + chunk];
            const uint32_t pairs[4] = {packed.x, packed.y, packed.z, packed.w};
            Q4_UNROLL
            for (int j = 0; j < 4; ++j) {
                const int k = 32 * seg + 8 * chunk + 2 * j;
                const float w0 = q4_as_f32(pairs[j] << 16);
                const float w1 = q4_as_f32(pairs[j] & 0xffff0000u);
                Q4_UNROLL
                for (int t = 0; t < T; ++t) {
                    acc[t] = q4_fma(w0, xs[t][k ^ lane], acc[t]);
                    acc[t] = q4_fma(w1, xs[t][(k + 1) ^ lane], acc[t]);
                }
            }
        }
    }
    const q4_item it;
    Q4_UNROLL
    for (int t = 0; t < T; ++t) {
        // The first step of q4_sum16 adds the unused high lane (+0); retain that step, including for signed zero.
        float v = __fadd_rn(acc[t], 0.0f);
        Q4_UNROLL
        for (int offset = 4; offset > 0; offset /= 2) {
            v += q4_shfl_xor(it, v, offset);
        }
        if (lane == 0) {
            a.y[(int64_t) t * a.ldy + row] = v;
        }
    }
}

}  // namespace

void q4g_bf16_head(q4g_stream_t s, const q4a_mm & a) {
    if (!q4g_bf16_head_supported(a)) {
        throw q4::error("q4g_bf16_head: unsupported projection");
    }
    auto * k = a.T == 1 ? &q4k_bf16_head_entry<1> : a.T == 2 ? &q4k_bf16_head_entry<2> :
              a.T == 3 ? &q4k_bf16_head_entry<3> : &q4k_bf16_head_entry<4>;
    Q4_LAUNCH(k, dim3((unsigned) (a.w.n_out / (nt / 8))), dim3(nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_bf16_head_check() {
    q4g_check_kernel(&q4k_bf16_head_entry<1>, nt, "q4k_bf16_head<1>");
    q4g_check_kernel(&q4k_bf16_head_entry<2>, nt, "q4k_bf16_head<2>");
    q4g_check_kernel(&q4k_bf16_head_entry<3>, nt, "q4k_bf16_head<3>");
    q4g_check_kernel(&q4k_bf16_head_entry<4>, nt, "q4k_bf16_head<4>");
}
#endif
