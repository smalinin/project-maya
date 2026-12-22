#include "mask.h"
#include "ggml-backend-impl.h"
#include "ggml-cuda/common-context.cuh"

namespace glimmer {
namespace {
// One row per query, contiguous groups of eight FP16 values per thread. Grid
// dimensions stay valid for the maximum context and a 2048-token chunk.
__global__ void fill_mask(uint4 *mask, int64_t *rows, int64_t *scatter,
                          int start, int width, int length, int cap, int window, bool draft) {
    const int row = blockIdx.y;
    const int col = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (col >= width)
        return;
    const int pos = start + row;
    const int end = start + length;
    const int base = scatter ? ((end + 255) & ~255) - width : 0;
    if (!col)
        rows[row] = pos % cap;
    if (scatter && !row && col < cap) {
        // Ring row end % cap is the oldest retained row.
        const int offset = end % cap;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int dst = col + j - offset;
            scatter[col + j] = end - cap - base + (dst < 0 ? dst + cap : dst);
        }
    }
    const int first = window ? max(0, pos - window + 1) : 0;
    const int last = draft ? end - 1 : pos;
    // DFlash uses the physical ring without the chronological scatter.
    const int key = col + base;
    uint4 bits;
    if (!draft && (key > last || key + 7 < first)) {
        bits = make_uint4(0xfc00fc00u, 0xfc00fc00u, 0xfc00fc00u, 0xfc00fc00u);
    } else if (!draft && key >= first && key + 7 <= last) {
        bits = make_uint4(0, 0, 0, 0);
    } else {
        unsigned words[4] = {};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int k = key + j;
            if (draft)
                k = end - 1 - (end - 1 - k + cap) % cap;
            if (k < first || k > last)
                words[j / 2] |= 0xfc00u << (16 * (j & 1));
        }
        bits = make_uint4(words[0], words[1], words[2], words[3]);
    }
    mask[size_t(row) * (width / 8) + col / 8] = bits;
}

// The projector sorts patches by 32x32 tile. Every tile (including the
// clipped edges) has even width and height, so groups of four never straddle
// a tile boundary. RoPE coordinates are one-based.
__global__ void vision_mask(uint2 *mask, const int *x, const int *y, int n) {
    const int row = blockIdx.y;
    const int col = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (col >= n)
        return;
    const bool same = (x[row] - 1) / 32 == (x[col] - 1) / 32 && (y[row] - 1) / 32 == (y[col] - 1) / 32;
    const unsigned word = same ? 0 : 0xfc00fc00u;
    mask[size_t(row) * (n / 4) + col / 4] = make_uint2(word, word);
}
} // namespace

void make_mask(ggml_backend_t backend, ggml_tensor *mask, ggml_tensor *rows,
               ggml_tensor *scatter, int start, int capacity, int window, bool draft) {
    auto ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    ggml_cuda_set_device(ctx->device);
    const int width = int(mask->ne[0]), length = int(mask->ne[1]);
    GGML_ASSERT(width % 256 == 0 && ggml_is_contiguous(mask));
    GGML_ASSERT(!scatter || (width >= capacity && capacity % 256 == 0 && start + length > capacity));
    dim3 grid((width + 1023) / 1024, length);
    fill_mask<<<grid, 128, 0, ctx->stream()>>>(
        static_cast<uint4 *>(mask->data), static_cast<int64_t *>(rows->data),
        scatter ? static_cast<int64_t *>(scatter->data) : nullptr, start, width,
        length, capacity, window, draft);
    CUDA_CHECK(cudaGetLastError());
}

void make_vision_mask(ggml_backend_t backend, ggml_tensor *mask, ggml_tensor *cols, ggml_tensor *rows) {
    auto ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    ggml_cuda_set_device(ctx->device);
    const int n = int(mask->ne[0]);
    GGML_ASSERT(n % 4 == 0 && n == mask->ne[1] && ggml_is_contiguous(mask));
    dim3 grid((n + 511) / 512, n);
    vision_mask<<<grid, 128, 0, ctx->stream()>>>(
        static_cast<uint2 *>(mask->data), static_cast<int *>(cols->data), static_cast<int *>(rows->data), n);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace glimmer
