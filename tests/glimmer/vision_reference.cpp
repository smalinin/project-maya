// Optional numerical reference only. Reads the same resized GVI1 RGB records
// as the engine, avoiding differences from video codecs or image decoding.
#include "mtmd.h"
#include "ggml-backend.h"
#include <fstream>
#include <vector>
#include <string>
#include <iostream>
using namespace std;
int main(int argc, char **argv) {
    if (argc != 5)
        return 2;
    ggml_backend_load_all();
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.vocab_only = true;
    auto model = llama_model_load_from_file(argv[1], mp);
    if (!model)
        return 3;
    auto params = mtmd_context_params_default();
    params.warmup = false;
    params.use_gpu = true;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    auto ctx = mtmd_init_from_file(argv[2], model, params);
    if (!ctx)
        return 4;
    ifstream in(argv[3], ios::binary);
    ofstream out(argv[4], ios::binary);
    uint32_t header[2];
    if (!in.read((char *)header, 8) || header[0] != 0x31495647)
        return 5;
    for (uint32_t i = 0; i < header[1]; i++) {
        int32_t h[4];
        if (!in.read((char *)h, 16) || h[1] < 1 || h[2] < 1 || int64_t(h[1]) * h[2] > 4096 * 784 ||
            (h[3] != 1 && h[3] != 2))
            return 6;
        vector<unsigned char> rgb(h[1] * h[2] * 3);
        vector<mtmd_bitmap *> frames;
        string prompt;
        for (int j = 0; j < h[3]; j++) {
            if (!in.read((char *)rgb.data(), rgb.size()))
                return 7;
            auto bmp = mtmd_bitmap_init(h[1], h[2], rgb.data());
            if (h[3] == 2) {
                mtmd_bitmap_set_mergeable(bmp, true);
                mtmd_bitmap_set_is_video(bmp, true);
            }
            frames.push_back(bmp);
            prompt += mtmd_default_marker();
        }
        auto chunks = mtmd_input_chunks_init();
        mtmd_input_text text{prompt.c_str(), prompt.size(), false, true};
        if (mtmd_tokenize(ctx, chunks, &text, frames.data(), frames.size()))
            return 8;
        size_t rows = 0;
        for (size_t j = 0; j < mtmd_input_chunks_size(chunks); j++) {
            auto chunk = mtmd_input_chunks_get(chunks, j);
            if (mtmd_input_chunk_get_type(chunk) != MTMD_INPUT_CHUNK_TYPE_IMAGE)
                continue;
            if (mtmd_encode_chunk(ctx, chunk))
                return 9;
            auto n = mtmd_input_chunk_get_n_tokens(chunk);
            out.write((char *)mtmd_get_output_embd(ctx), n * 6656 * sizeof(float));
            rows += n;
        }
        cerr << "reference rows " << rows << endl;
        if (!out || rows != size_t(h[1] * h[2] / (h[3] == 2 ? 3136 : 784)))
            return 10;
        mtmd_input_chunks_free(chunks);
        for (auto b : frames)
            mtmd_bitmap_free(b);
    }
    mtmd_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
