#pragma once
#include "ggml-backend.h"

namespace glimmer {
// A zero window selects global causal attention. Draft blocks can see
// every proposal in their own block, but no other sequence.
void make_mask(ggml_backend_t backend, ggml_tensor *mask, ggml_tensor *rows,
               ggml_tensor *scatter, int start, int capacity, int window, bool draft);
void make_vision_mask(ggml_backend_t backend, ggml_tensor *mask, ggml_tensor *cols, ggml_tensor *rows);
}
