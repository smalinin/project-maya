// Offline comparison only. Link to libllama from b13494, never into maya-glimmer.
#include "ggml-backend.h"
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
using namespace std;
using Clock = chrono::steady_clock;
static double ms(Clock::time_point t) {
    return chrono::duration<double, milli>(Clock::now() - t).count();
}
int main(int argc, char **argv) {
    if (argc != 4 && argc != 5) {
        cerr << "usage: reference model.gguf prompt.txt output-prefix [--extended|--split=9,9,10,10,10,4]\n";
        return 2;
    }
    ggml_backend_load_all();
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    bool extended = argc == 5 && string(argv[4]) == "--extended";
    vector<float> split(llama_max_devices(), 0.0f);
    if (argc == 5 && !extended) {
        string option = argv[4];
        if (option.find("--split=") != 0)
            return 2;
        istringstream counts(option.substr(8));
        string part;
        int n = 0, layers = 0;
        while (getline(counts, part, ',')) {
            int k = stoi(part);
            if (n >= int(split.size()) || k < 1)
                return 2;
            layers += k;
            split[n++] = float(k);
        }
        if (layers != 52)
            return 2;
        // The reference counts the output as layer 53. Place split boundaries between layers.
        split.front() -= .5f;
        split[n - 1] += 1.5f;
        mp.tensor_split = split.data();
    }
    auto t = Clock::now();
    auto *m = llama_model_load_from_file(argv[1], mp);
    if (!m)
        return 1;
    auto cp = llama_context_default_params();
    cp.n_ctx = extended ? 33280 : 8192;
    cp.n_batch = cp.n_ubatch = 512;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    auto *ctx = llama_init_from_model(m, cp);
    if (!ctx)
        return 1;
    cout << "load_ms " << ms(t) << endl;
    auto *v = llama_model_get_vocab(m);
    ifstream file(argv[2]);
    string prompt((istreambuf_iterator<char>(file)), {}), out = argv[3];
    vector<llama_token> ids(prompt.size() + 10);
    int len = llama_tokenize(v, prompt.data(), prompt.size(), ids.data(), ids.size(), false, true);
    if (len <= 0 || len > 512)
        return 2;
    ids.resize(len);
    ofstream idfile(out + ".ids");
    for (auto x : ids)
        idfile << x << " ";
    idfile.close();
    vector<int> cases = {len, 2047, 2048, 2049, 4097};
    if (extended)
        cases = {1,    127,  128,  129,  255,  256,  257,  2047, 2048, 2049,
                 2559, 2560, 2561, 4095, 4096, 4097, 8192, 8193, 8704, 32768};
    for (int n : cases) {
        llama_memory_clear(llama_get_memory(ctx), true);
        vector<llama_token> input(n);
        for (int i = 0; i < n; ++i)
            input[i] = ids[i % len];
        auto run = [&](llama_token *x, int count) {
            if (llama_decode(ctx, llama_batch_get_one(x, count)))
                exit(3);
            return llama_get_logits_ith(ctx, -1);
        };
        t = Clock::now();
        float *logits = nullptr;
        for (int i = 0; i < n; i += 512)
            logits = run(input.data() + i, min(512, n - i));
        double pp = ms(t);
        ofstream(out + "." + to_string(n) + ".f32", ios::binary)
            .write((char *)logits, 4 * llama_vocab_n_tokens(v));
        cout << n << " pp_ms=" << pp << " greedy=";
        t = Clock::now();
        const int steps = n == len ? 32 : 4;
        for (int i = 0; i < steps; ++i) {
            llama_token next = max_element(logits, logits + llama_vocab_n_tokens(v)) - logits;
            cout << next << ",";
            logits = run(&next, 1);
        }
        cout << " tg=" << steps * 1000 / ms(t) << endl;
    }
    llama_free(ctx);
    llama_model_free(m);
    llama_backend_free();
}
