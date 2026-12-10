// Project Maya - qwen4moe
#include "q4k_bf16_gdn.h"

#if defined(Q4_GPU_CUDA)
namespace {

constexpr int nt = 128;

// For these two GEMV plans there are eight chunks. Only the first N / 256 lanes of each output have work in each
// chunk. Pack the active lanes together, and load the BF16 weight vectors directly, once for all input columns.
template <int N, int T>
__global__ void Q4_LAUNCH_BOUNDS(nt) q4k_bf16_gdn_entry(const q4a_mm a) {
    constexpr int lanes = N / 256;
    __shared__ float xs[T][N];
    const int tid = threadIdx.x, lane = tid % lanes;
    const int row = blockIdx.x * (nt / lanes) + tid / lanes;
    Q4_UNROLL
    for (int t = 0; t < T; ++t) {
        for (int k = tid; k < N; k += nt) {
            xs[t][k ^ ((k / 32) & (lanes - 1))] = a.x[(int64_t) t * a.ldx + k];
        }
    }
    __syncthreads();
    const uint4 * w = reinterpret_cast<const uint4 *>(a.w.data + (uint64_t) row * a.w.row_bytes);
    float acc[T] = {};
    // Keep the four independent FMA chains and their fold from q4k_gemvx for every segment.
    Q4_UNROLL
    for (int seg = lane; seg < N / 32; seg += lanes) {
        float sums[T][4] = {};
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
                    sums[t][(2*j)%4]     = q4_fma(w0, xs[t][k ^ lane], sums[t][(2*j)%4]);
                    sums[t][(2*j)%4 + 1] = q4_fma(w1, xs[t][(k + 1) ^ lane], sums[t][(2*j)%4 + 1]);
                }
            }
        }
        Q4_UNROLL
        for (int t = 0; t < T; ++t) {
            acc[t] = (acc[t] + (sums[t][0] + sums[t][1])) + (sums[t][2] + sums[t][3]);
        }
    }
    const q4_item it;
    Q4_UNROLL
    for (int t = 0; t < T; ++t) {
        float v = lanes == 8 ? __fadd_rn(acc[t], 0.0f) : acc[t];
        Q4_UNROLL
        for (int offset = lanes / 2; offset > 0; offset /= 2) v += q4_shfl_xor(it, v, offset);
        if (lane == 0) {
            // The 4096-wide plan adds the unused second 16-lane group's zero after the butterfly.
            a.y[(int64_t) t * a.ldy + row] = lanes == 16 ? __fadd_rn(v, 0.0f) : v;
        }
    }
}

template <int N> void launch(q4g_stream_t s, const q4a_mm & a) {
    auto * k = a.T == 1 ? &q4k_bf16_gdn_entry<N, 1> : a.T == 2 ? &q4k_bf16_gdn_entry<N, 2> :
              &q4k_bf16_gdn_entry<N, 3>;
    Q4_LAUNCH(k, dim3((unsigned) (a.w.n_out / (nt / (N / 256)))), dim3(nt), 0, s, a);
}

}  // namespace

void q4g_bf16_gdn(q4g_stream_t s, const q4a_mm & a) {
    if (!q4g_bf16_gdn_supported(a)) throw q4::error("q4g_bf16_gdn: unsupported projection");
    if (a.w.n_in == 2048) launch<2048>(s, a);
    else launch<4096>(s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_bf16_gdn_check() {
    q4g_check_kernel(&q4k_bf16_gdn_entry<2048, 1>, nt, "q4k_bf16_gdn<2048,1>");
    q4g_check_kernel(&q4k_bf16_gdn_entry<2048, 2>, nt, "q4k_bf16_gdn<2048,2>");
    q4g_check_kernel(&q4k_bf16_gdn_entry<2048, 3>, nt, "q4k_bf16_gdn<2048,3>");
    q4g_check_kernel(&q4k_bf16_gdn_entry<4096, 1>, nt, "q4k_bf16_gdn<4096,1>");
    q4g_check_kernel(&q4k_bf16_gdn_entry<4096, 2>, nt, "q4k_bf16_gdn<4096,2>");
    q4g_check_kernel(&q4k_bf16_gdn_entry<4096, 3>, nt, "q4k_bf16_gdn<4096,3>");
}
#endif
