# Muse Glimmer text engine

The Linux CUDA engine builds the GGML core and CUDA backend from the sources in
`third_party/ggml-glimmer` and links them statically. It needs a CUDA toolkit including
cuBLAS, an NVIDIA driver, CMake 3.24 or newer and a C++20 compiler. The default targets
are sm_86 and sm_89. Set CMAKE_CUDA_ARCHITECTURES to override the targets.

Set M to a Muse Glimmer 1.5 30B text GGUF and T to a temporary directory.
From the Maya repository root run

~~~sh
cmake -S . -B "$T/build" -DMAYA_GLIMMER_ONLY=ON -DCMAKE_BUILD_TYPE=Release
cmake --build "$T/build" --target maya-glimmer --parallel 2
python tests/glimmer/standalone.py "$T/build/maya-glimmer" --model "$M"
"$T/build/maya-glimmer" --check --model "$M"
"$T/build/maya-glimmer" --plan --model "$M" --gpus 0 --max-context 8192
~~~

The interactive setup builds its own engine in build-glimmer. It creates
a symlink, extracts the GGUF's tokenizer and template, checks the GPU memory plan and writes
a JSON profile and launcher. For a noninteractive setup use

~~~sh
./maya.sh --setup --yes --no-start --model glimmer --model-dir "$M" --gpu 0 --context 8192
~~~

For BF16 select enough cards to hold all weights, KV and temporary buffers.
The runtime splits contiguous layers. The current text implementation uses full F16 storage
for both global and sliding layers, with an attention mask of 2048 tokens for the latter.
There is no draft or vision support in this build.

## Optional reference comparison

Only the comparison program needs llama.cpp. Set L to the b13494 checkout with its
CUDA build in build/bin. Maya and its setup run independently of this checkout.

Place a rendered prompt with one BOS in $T/prompt.txt. Use the same date, quantization,
GPU selection, layer placement and 512-token chunk size in both runs. The reference reads
the rendered text, tokenizes it, then writes token IDs, final logits and greedy continuations.
Use an absolute path for L and a UTF-8 prompt of 1–512 tokens.

~~~sh
g++ -O3 -std=c++17 tests/glimmer/reference.cpp -I"$L/include" -I"$L/ggml/include" \
    -L"$L/build/bin" -Wl,-rpath,"$L/build/bin" -lllama -lggml -lggml-base -o "$T/reference"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
"$T/reference" "$M" "$T/prompt.txt" "$T/vector" >"$T/vector.txt"
python tests/glimmer/parity.py "$T/build/maya-glimmer" "$M" "$T/vector" "$T/results"
~~~

The extended reference takes --extended after the output prefix. It includes a 32768-token
prompt. To compare six GPUs, expose the six devices in order, pass --split=9,9,10,10,10,4
to the reference and --gpus 0,1,2,3,4,5 --split 9,9,10,10,10,4 to parity.py.
Check the logged layer ranges before interpreting differences. The comparator tests greedy
tokens, final-position logits, prefix reuse, STOP and repeatability with an explicit seed.
Its short decode rates exclude the first token. The reference also processes the last
generated token, so timing comparisons are approximate.

For frontend tests point GLIMMER_TOKENIZER at the tokenizer directory in the setup profile
and run python -m unittest serve.test_glimmer_frontend.
