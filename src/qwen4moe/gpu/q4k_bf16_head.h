// Project Maya - qwen4moe
#pragma once

#include "../q4_gguf.h"
#include "q4a_mm.h"
#include "q4_gpu.h"

#if defined(Q4_GPU_CUDA)
inline bool q4g_bf16_head_supported(const q4a_mm & a) {
    const q4_wdesc & w = a.w;
    return w.type == q4::T_BF16 && w.n_in == 2048 && w.n_out >= 16384 && w.n_out % 16 == 0 &&
           w.row_bytes == 4096 && w.expert_stride == 0 && w.experts == nullptr && w.data != nullptr &&
           ((uintptr_t) w.data & 15u) == 0 && a.T >= 1 && a.T <= 4 && a.x != nullptr && a.ldx >= w.n_in &&
           a.y != nullptr && a.ldy >= w.n_out && a.cols == nullptr && a.tiles == nullptr &&
           a.epi == q4_epi_none && a.y2 == nullptr;
}

void q4g_bf16_head(q4g_stream_t s, const q4a_mm & a);
void q4g_bf16_head_check();
#endif
