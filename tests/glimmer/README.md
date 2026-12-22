# Muse Glimmer 1.5 30B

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

## DFlash-2 and visual inputs

In Setup choose **Add downloaded model**, select the main GGUF and review the
Drafter and Vision rows. Setup recognizes files by their metadata and shapes.
Choose **None** to disable either component. **Link files** creates symlinks.
For unattended setup, set D to the compatible Glimmer DFlash-2 GGUF and P to
the Glimmer 1.5 BF16 projector. Either optional path also accepts `off`.

~~~sh
./maya.sh --setup --yes --no-start --model glimmer --model-dir "$M" --gpu 0 --context 8192 \
    --glimmer-draft "$D" --glimmer-mmproj "$P"
"$T/build/maya-glimmer" --plan --model "$M" --gpus 0 --max-context 131072 \
    --dflash "$D" --spec-draft-n-max 4 --mmproj "$P"
~~~

The engine splits contiguous layers. Select enough cards for all weights, KV
and temporary buffers. The first GPU hosts the vision encoder. The last GPU
hosts DFlash-2 and the target output matrix. Tested target formats are BF16,
Q8_0 and UD-Q4_K_XL. Tested draft formats are Q4_K_M, Q8_0 and BF16.

* Drafting is optional. With a drafter, each step proposes up to
  `--spec-draft-n-max` tokens (1–15, default 4, below the prompt chunk size).
  The optional confidence cutoff `--spec-draft-p-min` ranges from 0 to 1 and
  defaults to 0. Only target samples are emitted. Batched CUDA arithmetic can
  change a near-tied choice relative to one-token decoding.
* The projector enables images and video on the same server. Setup installs
  Pillow and PyAV when selected. The server samples around two frames per
  second, up to 600 frames, and passes pairs in temporal order. A still
  image uses up to 1024 visual tokens and a pair up to 256, plus delimiters
  and timestamps. Video input accepts MP4/MOV, WebM/MKV and AVI.
* The engine always uses F16 KV. All 13 global layers keep the full prefix.
  The 39 sliding layers retain a 2048-token window plus space for one prompt
  chunk and speculative rollback. At the default 512-token chunk this uses
  2816 slots per local layer. Each slot shares a 3328-row workspace across
  the local layers on each GPU. The extra rows preserve tile alignment and
  the reduction order when a whole block is masked. CUDA builds the attention
  masks for the target, draft and vision encoder on the device. At 128K on
  one GPU this totals about 1.73 GiB for target KV and SWA workspace.
  Use `--swa-full` to compare with the 6.50 GiB full-cache path.
* Exact repeats reuse prompt logits. Appending a turn replays the final
  partial text chunk and any new tokens. A slot compares visual inputs by
  position, dimensions, frame count and RGB bytes. It retains up to 64 MiB
  of RGB in RAM and streams larger inputs. Reuse stops before a changed
  or uncached picture. An edit outside the available window requires a
  fresh prefill.
* Before a long answer overwrites the prompt window, Glimmer saves its
  sliding and DFlash caches in host RAM. With 512-token chunks and DFlash
  this costs about 162 MiB per slot that needs a snapshot. Global KV
  stays on the GPU. Only continuations of the same request can reuse
  generated rows.

## Concurrent requests

Choose **Answers at once** in Setup or in the web model settings. The default
is one request. Use `--parallel 2` in Setup or on the generated launcher for
two independent conversations in the same process. A launcher override is
saved in the profile. The allowed range is 1–8.

~~~sh
./maya.sh --setup --yes --no-start --model glimmer --model-dir "$M" --gpu 0 --context 8192 \
    --parallel 2 --glimmer-draft "$D" --glimmer-mmproj "$P"
"$T/build/maya-glimmer" --plan --parallel 2 --model "$M" --max-context 131072 \
    --dflash "$D" --mmproj "$P"
~~~

The main GGUF, drafter and projector weights are loaded once. Every slot has
its own CUDA streams, graphs, working buffers, full configured context and
draft state. For example, two 128K slots on one GPU use about 3.47 GiB for
the target KV caches and their shared-per-layer scratch space combined.
Other allocations, including the draft caches, are additional. Use `--plan`
to check the selected GPUs first. Concurrent requests compete for GPU
bandwidth and may each generate more slowly than a single request.

Maya automatically selects an idle slot with the longest reusable prefix.
Use the zero-based `id_slot` field on `/v1/chat/completions` to pin a
request. Requests pinned to the same slot wait for their turn. Additional
requests beyond the configured limit wait on the server. With more than one
slot, the native protocol advertises `multi=N` and tags every progress, token,
error and completion line with the request ID. `STOP <rid>` cancels only that
request. `STOP` cancels all current requests. Binary debug dumps require one
slot.

### Optional batched decoding

Set `--batch-decode N` in the engine arguments of a Glimmer JSON profile.
The default is 1 (independent streams). Use a value from 1 through
`--parallel`. To allow six requests to decode in groups of up to two, include
the following entries once in the profile's `args` array.

~~~json
["--parallel", "6", "--batch-decode", "2"]
~~~

Requests share matrix operations for the DFlash-2 proposals, the target
verification and the draft KV update of confirmed tokens. Without a drafter,
the target can batch single-token steps. Prefills run independently. Each
slot keeps its own attention masks, positions, rolling cache, convolution
boundaries and sampler. An idle slot never holds up generation. The scheduler
allows up to 4 ms to collect ready requests once a group can run. Smaller
groups can overlap on different GPUs. Bigger batches can reduce throughput
if they leave fewer groups to fill the pipeline. Quantized matrix kernels
can change with batch shape, so a fixed seed does not guarantee identical
output when concurrency changes.

The following CUDA test compares GPU masks and ring indices with a CPU
reference and checks compact attention against full attention. It takes an
optional GPU index and runs without model files.

~~~sh
cmake --build "$T/build" --target glimmer-swa-test --parallel 2
"$T/build/glimmer-swa-test" 0
~~~

For a CUDA check of packed logits, private caches and DFlash proposals, use
a Q8_0 target and a Q4_K_M DFlash-2 model on GPU 0. The test changes one
prompt while holding the other constant and verifies both directions.

~~~sh
cmake --build "$T/build" --target glimmer-batch-test --parallel 2
"$T/build/glimmer-batch-test" "$M" "$D" "$T/vector.ids"
~~~

To test concurrent generation, cache isolation and cancellation, use the
`.ids` file from the reference test below. Optional flags are forwarded to
the engine.

~~~sh
python tests/glimmer/parallel.py "$T/build/maya-glimmer" "$M" "$T/vector.ids" \
    --parallel 2 --dflash "$D" --mmproj "$P"
python tests/glimmer/prompt_cache.py "$T/build/maya-glimmer" "$M" "$P" "$T/vector.ids" \
    --dflash "$D"
~~~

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

To include optional components in parity.py pass `--dflash "$D" --mmproj "$P"`.
The projection test uses synthetic RGB data, including two different video
frames. The reference receives the same resized pixels as the native engine.

~~~sh
g++ -O3 -std=c++17 tests/glimmer/vision_reference.cpp -I"$L/tools/mtmd" -I"$L/include" \
    -I"$L/ggml/include" -L"$L/build/bin" -Wl,-rpath,"$L/build/bin" \
    -lmtmd -lllama -lggml -lggml-base -o "$T/vision-reference"
python tests/glimmer/vision_parity.py "$T/build/maya-glimmer" "$T/vision-reference" "$M" "$P"
~~~

For frontend tests point GLIMMER_TOKENIZER at the tokenizer directory in the setup profile
and run python -m unittest serve.test_glimmer_frontend serve.test_glimmer_vision.
