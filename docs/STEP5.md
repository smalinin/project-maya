# Step-5 Preview

Maya builds a separate CUDA engine, **maya-step5**, for Step-5 Preview. The tested starting point is the local eight-part IQ3_M-AntirezLike-AttnQ8_0-MTPQ6_K GGUF set. The file's architecture key is step35. Its Step-5 CSA indexer and geometry distinguish it from Step3.5.

Use the Step-5 Preview row in setup and choose **Add downloaded model**. Select the first shard of one quant, an optional MTP-only GGUF and one optional Step3VL projector. Link files indexes the original GGUFs and keeps them in place.
The packer and CUDA runtime accept Q2_K and IQ2_XXS expert weights, including mixed quantizations.

Example setup on this host:

    ./maya.sh --setup --model step5 --model-dir /home/sergei/.models/smalinin/Step-5-Preview/ --gpus 0,1,2,3,4,5 --context 32768 --no-start

Use the generated run script once setup has written the profile. The profile keeps the engine, pack, GPU order, context, KV type and drafting options in JSON.
New setup profiles use global Q8 and sliding-window F16 KV, indexed attention in CSA,
and prefill with `--chunk 256 --prefill-expert-cache-mib 384 --prefill-cache-repeat --prefill-pipeline-depth 8`.
With MTP enabled, setup writes the batch profile path as `expert-hot.mtp-batches-all.bin`
in the directory containing the linked GGUF files.
Repeating setup keeps explicit profile values and the existing prefill-cache repeat and indexed-attention choices.
Setup defaults to fixed MTP with three proposed tokens when a compatible drafter is available. With no MTP, it uses target-only generation. An explicit previous selection is preserved. The Models page can change KV and drafting separately. Setup with --drafting measure adds a calibration prompt
to the pack. The runtime compares zero to three draft tokens at the same placement and selects drafting only
when it improves generation by at least 5% in the paired trials. This measures a short prompt on the selected
hardware, so its result can differ from a long live workload.

## Reasoning effort

Step-5's supported levels are `low`, `medium`, and `high`. Maya writes the chosen level
unchanged into the chat prompt. Set `"reasoning_effort": "high"` in the run profile or request
it in the API to ask for the highest level. Maya's `auto` leaves the level out of the prompt.
For compatibility, old `max` or `xhigh` choices use `high`; they are not extra Step-5 modes.

## Engine options

| Option | Default | Effect |
| --- | --- | --- |
| --pack DIR | | Pack from tools/step5/pack_gguf.py, including the tokenizer |
| --model FIRST.gguf | | Open the source sharded GGUF directly, instead of --pack |
| --check | | Validate the model metadata and tensor extents without opening CUDA |
| --plan | | Report GPU layer boundaries, cache/weight budget and CPU experts before allocating weights |
| --max-context N | 32768 | Number of token positions |
| --chunk N | 128 | Prefill microbatch size |
| --kv f16 or q8 | f16 | Default K and V format for both layer types, separate from weight quantization |
| --kv-swa f16 or q8 | inherits --kv | K and V format for sliding layers and MTP |
| --kv-csa f16 or q8 | inherits --kv | K and V format for global layers in either attention mode |
| --attention-mode csa or dense | csa | Select regional CSA or full causal attention on global layers. Sliding-window layers and MTP keep their existing attention. |
| --drafting off, mtp or auto | mtp if available | Target only, fixed MTP, or paired calibration |
| --draft N | 3 | Maximum of 1–3 proposed tokens per round |
| --mtp-verify batch or serial | batch | Serial verifies with ordinary single-row target kernels. It is a slower reference mode. |
| --bf16-boundaries | off | Round activations at the attention/FFN norm outputs, before and after the output norm, and at MTP input norms. Residency, quantized projections and KV formats are unchanged. |
| --dump-logits FILE | | Diagnostic raw FP32 vocabulary rows. With `--ids` write one row. With `--serve` append a row after each successful request, without modifying generation. |
| --drafter FILE.gguf | | Select an external single-file Step-5 MTP head set |
| --cpu-threads N | half the logical CPUs | CPU expert workers |
| --reserve-mib N | 1024 | Per GPU reserve beyond the planned buffers |
| --profile FILE | pack/expert-hot.bin | Expert counts for initial residency and future runs |
| --expert-batch-profile FILE | `expert-hot.mtp-batches.bin` with MTP and an expert profile | Learn and use a separate profile of distinct experts in MTP verification batches. |
| --no-expert-batch-profile | | Use token visits alone for placement, even if a batch profile path is supplied. |
| --expert-batch-gpu ID | all mixed GPUs | Restrict batch ranking and learning to one selected, CUDA-visible GPU ID. |
| --expert-stage-cache-mib N | 128 | Maximum VRAM in MiB per partially resident GPU for reusing streamed experts during MTP decode. Set to `0` to disable. |
| --prefill-expert-cache-mib N | 0 | Maximum VRAM in MiB per mixed GPU for retaining streamed experts between prompt microbatches. |
| --prefill-expert-overlap | off | Overlap streamed expert uploads with prefill computation. |
| --prefill-cache-repeat | off | Redistribute existing cache slots by adjacent reuse without changing VRAM. |
| --prefill-pipeline-depth N | 2 | Adjust the number of microbatches per multi-GPU pipeline invocation (2..8). |
| --csa-block-topk | off | Try bounded block sorting for medium-length CSA prefill prefixes. |
| --no-learn | | Keep initial expert placement without updating the profile |
| --no-prefill-pipeline | | Process one prompt microbatch at a time across the devices |
| --no-mtp-prefill-opt | | Restore full MTP prefill and disable the prompt pipeline while MTP is active |
| --separate-experts | | Use separate expert matvecs in place of grouped kernels |
| --no-route-overlap | | Use blocking route downloads instead of CUDA events and a bounded pinned host buffer |
| --adaptive-mtp | off | Adapt the draft width within 1–`--draft` during each request. Requires MTP. |
| --fused-csa | off | Use the tensor-core score/reduction kernel for long CSA prefill batches (32 or more queries). |
| --indexed-attention | off | Use indexed MMA for selected regions on 192-wide GQA16 CSA layers, including asynchronous Q8 KV loads. |
| --csa-prefill-packed | off | Reuse scaled query fragments across selected-key tiles and compute warp merge weights once per head. Requires indexed attention. |
| --cuda-graphs | off | Capture Q8 Q/K/V projection and normalization for one to four decode rows. |
| --gpu-router | off | Select and group experts on the GPU for fully resident layers with grouped kernels and one to four rows. |
| --layer-split auto or L1,L2,... | auto | With an explicit split, start each later GPU at the listed target layer. The order follows the selected GPUs. KV and weight budgets still apply. |
| --expert-misses cpu, gpu or auto | auto | Choose how to compute off-VRAM experts during decode, MTP verification and prefill. |


The CUDA engine maps quantized weights in place, reserves cache/working memory, and splits contiguous layers over the selected cards. For remaining experts the runtime defaults to comparing the CPU path against GPU staging. The profile identifies the target files and their timestamps. The runtime starts from the saved counts and can promote hotter experts during generation. Prompt pipelining runs two chunks across separate devices. Grouped prefill uses different intermediate precision from separate expert calls. Use the same expert path and chunk size when comparing greedy answers. MTP uses its own per-head cache, so the trunk commits only tokens accepted by verification.

The image encoder uses the Step3VL patch and overview markers and sends its F32 embeddings to the Step-5 engine. Setup defaults to the CPU encoder so the text model can keep more experts in GPU memory. CUDA devices are hidden only from the CPU encoder so probing them cannot reserve VRAM. The CUDA vision build supports both local projectors, BF16 and Q8_0. To keep the projector on the first selected GPU, set `"gpu": true` and `"resident": true` in the profile's vision section. It warms up before the text model plans its use of the remaining VRAM. The text engine handles causal position numbering for the embedding rows.

The GGUF advertises a 1M context. Treat that as a model metadata limit. Use the memory preflight before raising context. The first path is CUDA on Ampere/Ada with one conversation and layer splitting. Context shifting, tensor parallel and HIP are not part of this port's first pass.

With sampling enabled, Step-5 uses a fresh random seed for each native generation request
unless a seed is supplied. Set a positive `seed` in the API request or `sampling.seed`
in the server profile for reproducible sampling. Greedy generation does not draw random numbers.

## CSA indexer

The CSA path follows the StepFun arithmetic checked by the Step-5 llama.cpp reference.
K uses LayerNorm, Q uses zero-centered RMSNorm, and the indexer rounds projection/affine and
rotary boundaries to BF16. Its 32-dimensional RoPE uses accurate trigonometry even in a
fast-math CUDA build. Eight-token summaries are compressed with the per-coordinate denominator
floor and rounded to E4M3FN; the Q proxies use the same FP8 rounding. Each of the four providers
scores a region as `sum(ReLU(dot) * signed_weight * 0.5)` over its four heads.
Both the cuBLAS and fused paths use that formula and causal mask. The top 512 completed regions
are selected independently per provider and the visible part of the current region is appended.
The attention reads the original K/V rows, not their summaries. CSA startups report
`csa_formula=stepfun`. Completed summaries stay indexed by absolute region. The raw BF16
indexer K/Z live in a region-aligned circular buffer sized for one microbatch and its unfinished
region. It is also large enough for a rejected MTP draft. A tentative summary is recomputed
when its region closes on a different accepted sequence.

## Dense attention

Pass `--step5-attention dense` to setup or add `"--attention-mode", "dense"` to the JSON
profile's `args`. Setup preserves a previous choice. Dense uses every causal key on global
layers and does not load or update the CSA indexer. SWA and MTP still use their 512-token
window. This corresponds to llama.cpp's `LLAMA_STEP5_EXPERIMENTAL_DENSE=1`, not legacy
attention. The attention mode is fixed at startup because it changes the cache layout.

The two modes already use the full causal prefix below the CSA selection threshold (around
4K tokens). Dense can slow down long prompts substantially. For a quality comparison,
match KV format, prompt/template, sampling, and drafting, and remove
`--indexed-attention` from the profile initially. Startup reports `attention_mode`.
The native `STAT` reports `dense_attention_calls` and `csa_select_calls`.

For mixed KV, pass `--kv q8 --kv-swa f16` to the runtime, or combine `--kv q8` and
`--step5-kv-swa f16` in setup. `--step5-kv-csa` overrides the global format. Existing
profiles with only `--kv` continue to use one format. The web settings offer both overrides.
`INFO` reports `kv_swa` and `kv_csa` even when those formats are the same.

For a same-placement MTP comparison, keep the MTP blocks loaded and run fresh requests with
native wire options `spec=1`, `mtp_verify=serial` and `mtp_verify=batch`. Use the same input IDs,
seed, expert path and cache policy, and turn off expert learning. In serial mode the target
commits and verifies one token at a time, retaining the drafter's proposals but not its batched
numerics. Batch stays the default. The `--bf16-boundaries` experiment does not make a quantized
GGUF mathematically equivalent to a BF16 checkpoint.

The `top_k=0` sampler starts with a small sorted prefix and expands it as needed
against the full-vocabulary probability mass. It uses the original full sort if
the cutoff is numerically ambiguous or the prefix grows too wide. Temperature,
nucleus selection, tie ordering and seeded draws are preserved.

## MTP expert placement

With MTP and a regular expert profile (`--profile` or the default from `--pack`), Step-5 enables
batch ranking by default and derives the filename by replacing the visit profile's extension with
`.mtp-batches.bin`. Use `--expert-batch-profile FILE` to choose another file or
`--no-expert-batch-profile` to disable the sidecar. GPU layer splits and per-layer resident quotas
remain unchanged. At the next startup it ranks experts in partially resident layers using an equal mix
of normalized lifetime token visits and normalized verification batch counts. A batch counts each
expert once even when several rows use it, including rows the target later rejects. Prefill is not
counted. Missing or incompatible batch profiles leave the original visit ranking in place.
`--no-learn` loads both profiles without changing them. Use a separate file from `--profile`.

## Experimental paths

The indexed kernel is opt-in and runs only once a query needs CSA selection. Dense, sliding-window
and short-context attention keep the direct path. The kernel follows the Step-5 indexed MMA arithmetic
in llama.cpp: scale Q in FP16 before FP32 QK, and accumulate PV in FP16 with a shifted softmax maximum.
It stages selected Q8 rows without a full dequantized cache. CTA splitting and the rest of the model
can still change logits relative to llama.cpp or the direct FP32 path. Unsupported head layouts use
the direct path. The QKV graphs do
not capture the full model or its CPU routing. A scratch-buffer resize invalidates captured graphs.

Adaptive MTP starts each request at the configured maximum, shortens on poor acceptance and probes an
extra token after four fully accepted drafts. The target still verifies each token. EOS, cancellation
and a draft shortened by the remaining budget do not change the acceptance policy. Startup calibration
continues to compare fixed widths, and the selected width becomes the adaptive cap.
MTP prefill now prepares only the K/V projections of its three sliding-attention heads. Prompt
microbatches entirely outside the final 512-token window are skipped. The microbatch that overlaps
the boundary keeps its original size so the quantized matmul follows the same path. The model still
processes the entire prompt and drafts only after prefill. MTP works with the two-microbatch GPU
pipeline. Compare it with the original path using `mtp_prefill=0` or with just the pipeline off using
`pipeline=0` in the local GEN protocol. `trace_draft=1` returns proposed token IDs for diagnostics.
STAT reports `mtp_prefill_rows` and `mtp_prefill_pipeline` to confirm the actual path.

The resident GPU router performs the same expert selection and normalization as CPU routing. It does
not skip experts. It falls back to CPU routing on partially resident layers, unsupported expert formats,
and larger batches. When learning is on, it reads back the selected IDs in batches and updates the profile
only for committed tokens. As with other GPU kernels, floating-point differences can affect near ties.

`--expert-misses gpu` forces off-VRAM expert weights through a reusable buffer and runs
the rows for each expert together. The bounded staging buffer is provisioned at startup, up to 32 MiB
each of pinned host memory and device memory per eligible GPU. The CPU path is used when staging is
unavailable. `auto` starts on CPU, samples both paths, and periodically rechecks the alternative.
It compares observed layer latency per token on each GPU, including transfers and overlapping work.
Decode, MTP verification and prompt batches have separate timing categories. GPU staging needs at least
a 10% advantage. Low-reuse prompt batches stay on CPU. Timings are kept for the life of the engine.

The local protocol accepts `adaptive=0|1`, `fused=0|1`, `indexed=0|1`, `graphs=0|1`, `gpu_router=0|1`
and `misses=cpu|gpu|auto` per GEN request. The default `--expert-misses auto` provisions the GPU
staging buffer. Starting with `--expert-misses cpu` omits it. The STAT counters report actual
GPU-routed layers and CPU or GPU miss batches, in addition to kernel use, graph replays and draft-width changes.

### Streamed expert cache

Step-5 uses a budget of 128 MiB per partially resident GPU by default when MTP is enabled. To override
it, pass `--expert-stage-cache-mib N` to setup or add `"--expert-stage-cache-mib", "N"` to the profile's
`args`. Set `N` to `0` to disable it. Setup preserves an explicit setting when reconfiguring that model.
The cache does not reduce resident expert slots. A GPU without suitable staging or enough spare memory
keeps the original path.

With MTP enabled, normal HTTP requests reuse recently streamed weights without any extra request option.
Each request starts with an empty LRU cache. Prefill, CPU misses, and generation without MTP bypass it.
`GET /metrics` reports the requested budget, actual allocated bytes and number of participating GPUs under
`engine`. Hits, fills and saved bytes appear under `tiers.now` during or after a request.

For local protocol comparisons, `stage_cache=0|1` overrides the launch default. The older
`--stage-cache-test-mib` flag only provisions the cache without enabling it by default. `freeze_experts=1`
disables profile updates for an isolated comparison request.

### Prefill expert cache

`--prefill-expert-cache-mib N` uses spare reserve for a separate, bounded prompt cache. It does not
reduce resident expert slots or change the MTP decode cache. It applies only when nonresident expert
weights would be uploaded to a GPU. Each layer has its own slots, so a walk through the other layers
cannot evict those weights. Current hits are protected. New admissions prefer repeated experts from
the preceding microbatch, then larger route groups. The weights and the expert accumulation order are
unchanged. The prefill miss tuner tracks this path separately from uncached prefill and decode.

For A/B tests at one placement, provision the cache at launch and use `prefill_cache=0|1` per native
GEN request. `trace_prefill_experts=1` reports each layer's most frequently repeated nonresident experts
as `id:count` in `PREFILL_EXPERTS` lines. Only consecutive GPU-streamed microbatches are counted.
`STAT` reports prompt H2D bytes, adjacent repeats, hits, fills and bytes saved. The cache is reset per
request and setup preserves its budget. With CPU-only misses or insufficient spare reserve, prefill
continues without this cache.

### Overlapping prefill uploads

When started with `--prefill-expert-overlap`, a mixed GPU can provision one extra pinned/device
weight slot without changing placement or either expert cache budget. The first cold expert begins
uploading before resident expert computation. A separate copy stream alternates the slots and waits
for their last use before overwriting them. Cached experts need no copies. The GPU computes experts
and accumulates their results in the same order as the serial staging path. Decode does not use this
overlap. If there is insufficient spare memory, the GPU continues on the serial path.

With slots provisioned, use `prefill_overlap=0|1` per native GEN request for an A/B test in one process.
The automatic CPU/GPU miss tuner measures the overlap path separately. `INFO` reports provisioned
GPUs and bytes, and `STAT` reports prefill batches and expert uploads using the copy stream.
Setup preserves the launch option and accepts `--no-prefill-expert-overlap` to remove it.

### Prefill quota, pipeline and CSA diagnostics

The optional repeat quota begins from the fixed distribution. After four microbatches and every
eight thereafter, it ranks slots by observed consecutive reuse of the experts on that card.
A quota change retains hot slots in place and does not allocate or copy any extra weights.
With `trace_prefill_experts=1`, `PREFILL_QUOTA` shows the final quotas and number of redistributions.

The pipeline depth changes how many microbatches advance before the next fill and drain, without
changing the microbatch size or GPU placement. The one in-flight activation buffer per link is
unchanged. Native requests can use `prefill_cache_repeat=0|1`, `prefill_depth=2..8`,
and `prefill_timing=1`. The latter reports per-GPU host waits, wall time by pipeline phase and expert
weight H2D bytes. With `prefill_expert_timing=N` (1..64), time a sampled MoE microbatch every N
chunks. The report separates H2D transfers, resident/shared and streamed GPU streams, CPU staging,
routing and the CPU miss tail. Event intervals can include launch gaps and can overlap other work.
Leave this sampling off during latency measurements.

The block selector preserves stable score ties and physical region order. It falls back to the
streaming radix selector outside the supported prefix range. To compare in one process, use
`csa_block_topk=0|1`. `csa_timing=1` samples the score, top-k and attention stages with CUDA events.
`verify_csa_topk=1` additionally checks the full selected row lists against the streaming selector.
Verification adds work and should be left off when measuring speed.

`csa_prefill_packed=0|1` compares the two indexed MMA paths at the same placement. The packed path
preserves the query cast, score and value reduction order. It does not change KV storage or select
new regions, and does not apply to decode, SWA or Dense. `STAT csa_packed_calls` counts its calls.
`csa_ids_digest=1` reports a fingerprint of selected physical rows per GPU for comparisons. With
`csa_timing=1` it hashes only the microbatches not sampled for stage timing.

CSA prefill reserves score and dot workspaces at the first pruned query, based on the actual
prompt length. The score matrix layout and the selector still use each slice's own dimensions.
The existing maximum-context budget already covers these workspaces. Native tests can disable
reservation with `csa_workspace_reserve=0`, clear just those two workspaces before a request with
`csa_workspace_reset=1`, and report allocations and capacities with `csa_workspace_stats=1`.

## Checks

- tools/step5/check_synthetic.py compares the synthetic CUDA forward against NumPy and checks F16/Q8_0, two GPUs, MTP and prompt replacement. It uses the GGUF Python writer and NumPy.
- step5_csa_test checks region selection, provider scores, cache wrap/rollback, compression and resident expert routing on CUDA.
- step5_sampling_test checks the optimized sampler against full sorting and compares RNG state.
- step5_misses_test checks the CPU/GPU miss policy and the reuse threshold.
- step5_stage_cache_test checks cache keys, hits, resets and LRU eviction.
- step5_plan_test checks contiguous six-device placement on the host.
- tools.test_setup_step5 checks local links, native engine selection and profile settings.
