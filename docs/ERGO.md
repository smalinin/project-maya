# Ergo on Maya

Ergo uses the standalone CUDA executable `maya-ergo`. The current runtime is
text-only and uses F16 KV. It memory-maps the original GGUFs and keeps the layers
and as many routed experts as the selected GPUs can hold. Non-resident expert
weights are staged on demand. No GGUF conversion or weight copy is needed.

## Link a local model

Pick **Ergo**, then **Add downloaded model** and the directory that holds every
GGUF shard. **Link files** points to those existing files. Setup builds the
runtime and writes a Maya profile and a launch script. Select the CUDA GPUs
before choosing the context. The menu includes 128K, 256K and 512K.
For a split calibration recorded at 128000 tokens, use `--context 128000`.
Start with 8K on a machine that has not run Ergo.

For a non-interactive setup with no server start:

```sh
./maya.sh --setup --yes --no-start --model Ergo --model-dir /path/to/Ergo \
  --gpus 0,1,2,3,4,5 --context 8192
```

To inspect the files and placement without loading model weights:

```sh
build/maya-ergo --gguf /path/to/Ergo-IQ2_S-00001-of-00009.gguf --check
build/maya-ergo --gguf /path/to/Ergo-IQ2_S-00001-of-00009.gguf --max-context 32768 --plan
```

## Ergo 1.0 Compact GGUF

Compact uses one routed expert count per layer in `ergo.expert_count`. The
runtime validates the router and expert tensor shapes against that count,
uses it for routing and placement, and keeps support for the original scalar
metadata. Compact's mixed IQ2_XXS and Q2_K expert weights run directly from
the GGUF. Setup creates a separate hot expert profile for Compact. Do not
reuse expert counts or a TG split calibration from a different Ergo GGUF.

During ordinary decode, the CUDA router selects the top eight experts on layers
with IQ2_XXS up weights and IQ2_XXS or Q2_K down weights. Fully resident layers
keep expert selection and execution on the GPU. On partially resident RHT256
layers with at least eight decode cache slots, the host reads the selected IDs,
resolves permanent and cached expert addresses, and uploads any missing weights.
The GPU projects the eight selected experts together. The up projection uses
the up rotation, and the down projection applies its own rotation after squared
ReLU. Expert outputs are normalized individually and summed in route order.
Batched DSpark verification, tensor tracing and unsupported placements use
the host router. Serial DSpark retains eligible GPU decode kernels.

`gpu_routed_layers` counts CUDA-routed decode layers. `decode_expert_up=reference`
selects the host reference for a native request. `MAYA_ERGO_GPU_ROUTER=0`
selects the original host sigmoid at startup. The CUDA router and its host
reference round the sigmoid at the same FP32 boundaries. The system host
`expf` can round a gain differently, which can change subsequent quantized
activations and logits. Profile learning and split recording retain the
selected expert IDs.

## Magnitude IQ2_XXS GGUF

Magnitude's Ergo GGUF uses the same text graph, but its dense tensors store
raw E4M3FN codes and separate UE8M0 scales. The Ergo loader identifies this
dialect by its versioned operand metadata, checks the scale tensor for each
matrix (even across files), and counts both in GPU placement. Magnitude leaves the
residual gate logits unmerged. Maya folds them into the post norm and residual
multiplier at upload time, as the ordinary Ergo GGUF converter does. The weights
stay in the original GGUF and are not expanded to BF16 at startup.

Routed tensors named `*.rht256.weight` need a matching sign mask for each
matrix. Supply `--rht-basis <file>` in both `--check` and the run profile.
The sidecar stores negative-sign bits low-bit first, one per input
coordinate. For each matrix the runtime checks its shape and a fingerprint
of the first 4096 weight bytes. Do not substitute a generic Hadamard mask or
reuse a sidecar from a different quant. The runtime applies the signed
Hadamard on up and down inputs separately, before quantizing the activation.
With `--prefill-experts grouped`, IQ2_XXS reuses the up rotation for a prompt
row across its selected experts, and batches each expert's up/down GEMVs
while preserving route order. The ordinary IQ2_S path is unchanged.

`--prefill-mxfp8 grouped` shares each decoded E4M3FN weight and its UE8M0 scale
over up to four input rows in the Q/K/V, attention output, and MLP projections.
It retains independent F32 accumulators and the reference single-row
arithmetic. It neither expands the weights nor requantizes activations.
Both grouped paths need `--prefill-batch` of at least two.

Use `--expert-profile-save /writable/path/ergo-expert-hot.txt` to learn and
reload the model-specific expert counts on subsequent starts. The runtime
can learn during multi-GPU prefill, with one writer per layer and an atomic
save after each completed request. A profile changes which experts are
preloaded, not the routing or the result. To prepare
the sidecar offline, use the corresponding unrotated Ergo checkpoint in
GGUF. The optional helper reads samples from both files and rejects sign
masks that disagree across independent expert samples. It requires the
`numpy` and `gguf` Python packages.

```bash
PYTHONPATH=tools python -m ergo.recover_rht /path/to/rotated-first.gguf \
  /path/to/matching-unrotated-first.gguf /path/to/ergo.rht256
```

The Magnitude distribution may label its tokenizer as `ergo` and omit SPM
scores. A Maya profile can point to the tokenizer exported from a matching
Ergo SPM GGUF after verifying the token list, special IDs and chat template.
For a new setup, put the `.rht256` file and the exported `tokenizer/`
directory next to the first model GGUF or select the two files in the
interactive setup. Maya finds them through the model link and checks that
they match before writing the profile. Reconfiguration preserves the
explicit `--rht-basis` and tokenizer paths. The format does not supply vision.

## Optional DSpark

Ergo DSpark is stored in a separate GGUF. The runtime supports Q8_0 and
K-quants, including mixed drafters with Q2_K FFN matrices. Select the GGUF
as **Drafter** when linking Ergo. Drafting is off by default and can also
be toggled in the model's settings. In non-interactive setup,
`--drafting on` enables the linked drafter and prefers Q8_0 if there is no
previous selection. For a hand-edited profile the runtime arguments are
`--dspark /path/to/Ergo-dspark-Q8_0.gguf --draft-max 3`.

The drafter shares the target embedding and LM head and adds weights and KV to
the last GPU. Its keys use F16, but its values use F32 because draft V can
overflow F16 even with these quantized weights. Target K/V remains F16. The
memory preflight accounts for the drafter's memory. DSpark is optional and its
default verifier is serial. `--draft-verify batch` evaluates the anchor and
proposals together, then commits only the verified prefix. It uses the target
sampler, including the same RNG draw for the replacement after a rejection.
Serial verification keeps GPU routing, CUDA Graphs and fused target attention
where eligible. Both verifiers can use the multi-GPU prefill pipeline. The
pipeline captures the retained draft context by microbatch and commits it in
order on the last GPU. Benchmark both modes and a run without a drafter.

## Batched prefill

Setup defaults to `--prefill-batch 512` for new full IQ2_XXS profiles
(`general.file_type = 19`), 256 for Compact and 32 for other Ergo profiles.
Reconfiguration preserves the configured batch size.
A run profile can use batches up to 512. Larger batches reserve more VRAM for provisional KV and
batched projections, which can displace resident experts. Check `--plan`
for both workspace and non-resident weights. The setting controls prompt
processing, not the number of draft tokens verified in decode.

For new profiles and missing
options during reconfiguration, it also sets `--prefill-attention batched`
on 128-wide heads and `--prefill-experts grouped`. On multiple GPUs, setup selects `--prefill-pipeline 8` for Compact and full IQ2_XXS
profiles and 2 for other Ergo profiles. Magnitude profiles also default to
`--prefill-mxfp8 grouped`. Setup leaves
these options off if the batch size is explicitly `1`, and preserves explicit
choices such as `reference` or pipeline depth `1`. Existing profiles are not
rewritten until setup is run again.

Each routed expert needed by multiple rows in a microbatch is loaded from
host memory once. Its normalized results are still summed per token in the
original route order. A direct invocation of the standalone engine without
these flags keeps the serial reference defaults. `--plan` reports GPU
workspace under `batch`.

`--prefill-attention batched` shares K/V reads across four global queries and
launches window attention for up to 16 queries together. SWA reads the committed
ring and the current batch in chronological order. Both use the reference F32
reduction order and F16 K/V. `global-batched` selects row-wise SWA with the
same grouped global attention for comparisons. `tiled` uses batched SWA and,
from 1024 visible keys on SM80+ with 128-wide heads, a causal WMMA global kernel
with F32 accumulation and partial softmax merging. Its different arithmetic can
change logits and generated tokens. `pp_swa_batches` and `pp_tiled_batches`
count layer invocations.

`--prefill-pipeline N` supports depths 1 through 8. Each wave advances up to N
full microbatches through consecutive GPU layer partitions, then commits any
partial tail. Depth 1 is serial. Each GPU commits its local KV before processing
the next chunk. The same activation buffer per link is reused at every depth.
Boundaries without peer access transfer through pinned host memory.
Tensor tracing disables pipeline overlap. Learning or loading an
expert profile and using the prefill expert cache are compatible.
Setup preserves the flag. On an engine launched with the pipeline active,
native `GEN` can set `prefill_pipeline=1..8` without invalidating the
prefix. `PP_PIPELINE pairs=N` reports the number of overlapped pairs.

`--prefill-experts grouped` shares IQ2_S or IQ2_XXS expert weights across several
prompt tokens in one projection. It retains the scalar path for single
routed rows, other quant formats, decode and speculative verification.
Compact layers with IQ2_XXS up and Q2_K down also use grouped projections.
This mode requires `--prefill-batch` of at least 2. Affected
GPUs reserve up to 16 rows of scratch counted in `--plan` (about 0.9 MiB
per GPU for Ergo IQ2_S at batch 32). RHT256 additionally reserves rotation
scratch. Expert cache and pipeline policies
are unchanged. With grouped workspace reserved, native `GEN` may select either mode
with `prefill_experts=reference|grouped`. Changing this setting with the device-side
router enabled rebuilds the prefix.
`pp_group_rows` and `pp_group_calls` count grouped work. This setting also
batches Q8_0 attention projections with Q4_K or Q8_0 feed-forward
projections, as used in Compact. The plan includes the extra workspace for
eligible layers. `MAYA_ERGO_PREFILL_PROJECTIONS=0` selects row-wise projections
at the same planned placement for comparisons. `pp_quant_batches` counts layers
processed in this path. With MXFP8 workspace
reserved, `prefill_mxfp8=reference|grouped` selects the MXFP8 projection path
and rebuilds the prefix on a mode change. `pp_mxfp8_batches` counts layers
and batches processed by that path.

With `--prefill-experts grouped`, `MAYA_ERGO_PREFILL_GPU_ROUTER=1` opts into
device-side top-8 selection, expert bucketing and tiled up/down projections on
fully resident Compact and Magnitude IQ2_XXS RHT256 MoE layers. Results are summed in the original top-8
order. Profile learning copies selected IDs asynchronously for the usual
per-layer commit. Other routed layers keep their CPU dispatch. The planner
includes scratch for sorted rows and projections. `pp_device_routes` counts
eligible prompt-layer invocations. The GPU uses the resident router's sigmoid
rounding, which can differ from the CPU prefill path. Set the same variable to
`check` to compare ordered expert IDs and gains against the CPU on identical
scores. `pp_route_checked`, `pp_route_id_diffs` and `pp_route_gain_diffs` give
the counts. This diagnostic synchronizes each checked layer. The default is off.

With the workspace provisioned at launch, native `GEN` requests can select
`prefill_attention=reference|global-batched|batched|tiled` at the same placement. A mode change
rebuilds the prompt prefix.

The engine reports cold expert references in `pp_staged`, actual uploads in
`pp_uploads`, and uploaded MiB in `pp_expert_mib` after prefill. During a draft
batch, tentative SWA and global K/V stay in separate buffers. `--trace` also
prints `verify POSITION ROWS COMMITTED` for each checked draft block.

For ordinary token generation, IQ2_S and IQ2_XXS reuse the up projection's
quantized input across the selected experts. With RHT256, the up rotation
also runs once per layer and token. Expert-specific down projections and
route summation are unchanged. Compare against the old path with the
native request option `decode_expert_up=reference`. The
`decode_up_reused` counter counts layer-token pairs using the reuse path.

The `STAT` counters `tg_gpuN_h2d_mib` and `pp_gpuN_h2d_mib` separate expert
uploads by CUDA device and phase. `tg_gpuN_step_ms` is host wall time spent
in regular token steps on that device, including synchronization.
`tg_gpuN_upload_host_ms` is time inside the host upload calls, not measured
copy-engine time. Counters are cumulative within one request.

Set `MAYA_ERGO_TG_PROFILE_EVERY=32` in the profile's `env` to sample one
ordinary decode step in 32 per request, starting with the first step. The
default is off. `STAT` then includes `tg_gpuN_sample_tokens` and per-device
`tg_gpuN_cuda_*_ms` sums for those steps. The categories separate attention,
dense/shared FFN, routing transfers and CPU wait, routed experts, expert H2D,
the LM head, and embedding/handoffs/logit readback. The profiler reuses
events and reads them after the existing stream wait. Because expert uploads
come from pageable mapped GGUF, the H2D stream span can include driver
staging or submission gaps. Do not add host upload call time to the CUDA
timeline or interpret it as pure PCIe bandwidth.

`STAT` also splits attention timing into `_cuda_qkv_ms`,
`_cuda_attention_kv_ms` and `_cuda_attention_out_ms`. The latter two stages
are the score/softmax/value pass and the output projection, respectively.

An experimental split adviser can record up to 256 ordinary decode steps
with `--serve --tg-split-record <file>` (no DSpark). It writes sampled layer
timings and expert IDs, not prompt or output tokens. Pass the file to
`--plan --tg-split-profile <file>` with the same model, context, CUDA device
order and hot expert profile. The plan compares the current split against
feasible one-layer boundary moves. It replays the per-device LRU and
estimates cross-device compute using similarly shaped layers. The result
is workload-specific. For `--serve` with `--layer-split auto`, an explicitly
provided v2 calibration can select the split at startup. The model
fingerprint, context, ordered CUDA UUIDs and PCIe slots must match. A stale
or unavailable trace falls back to the memory split, and an explicit
layer split always takes precedence. The selector does not reload a
running model or run benchmarks at startup.
For full IQ2_XXS with auto split on multiple GPUs and without DSpark,
setup looks for `ergo-tg-split-calibration.tg` in the linked model folder,
beside the original GGUF and beside the RHT256 basis, in that order.
The runtime checks whether the saved calibration matches at startup.

`MAYA_ERGO_TG_KV_SPLIT_MIN=8192` opts into fused softmax/value CUDA attention for
ordinary 128-wide global decode once that layer reaches 8192 tokens.
Shorter contexts, SWA, prefill and batched DSpark verification retain the reference path.
K/V storage remains F16. The fused kernel keeps the reference softmax
and value accumulation order, with no extra device workspace. Setup enables
it for 128-wide heads. The standalone engine defaults to off, and a profile
can explicitly disable it with `MAYA_ERGO_TG_KV_SPLIT_MIN=0`.

The Ergo setup reads the GGUF metadata to choose profile defaults. For full
IQ2_XXS models (`general.file_type = 19`), it enables `MAYA_ERGO_GPU_ROUTER=1`
and `MAYA_ERGO_TG_GRAPHS=1` for ordinary generation. The shared FFN runs on
the layer's GPU. To choose a helper during setup, pass an explicit
`--env MAYA_ERGO_TG_SHARED_FFN=GPU:LAYERS`. Compact uses its own defaults
when `ergo.expert_count` contains per-layer counts.

The following options in the profile's `env` control single-response latency
for ordinary decode and serial DSpark where supported.

- `MAYA_ERGO_TG_GRAPHS=1` lazily captures and replays each eligible MoE
  layer's decode work. Fully resident layers capture the shared FFN, routing
  and routed FFN. Partially resident RHT256 layers use a stable device address
  table for routed projections and the residual. With load overlap disabled,
  their graphs also include the shared FFN. Attention and KV writes run eagerly. Sampled profiling steps and
  layers using the remote FFN also run eagerly. A GPU falls back to eager
  launches if capture or instantiation fails.
- `MAYA_ERGO_TG_LOAD_OVERLAP=1` lets the local shared FFN run while the host
  resolves the GPU router's top-8 and uploads missing experts on a copy
  stream. It applies to cache-backed decode layers. The routed FFN waits for
  the new weights before reading them. With TG timing enabled, the H2D phase
  on these layers reports the part of weight lookup and upload still exposed
  after the shared FFN.
- `MAYA_ERGO_TG_SHARED_FFN=1:31,32,33` runs the shared FFN of layers 31–33
  on CUDA-visible GPU 1 while the owner computes routed experts. GPU and layer
  numbers are zero-based. Each layer must be eligible for CUDA routing on a
  different GPU. Activations cross via pinned host buffers. On RHT256 models,
  only the routed experts apply the rotations. The helper computes the original
  shared FFN using its weights and associated MXFP8 scales. The planner reserves
  these weights and the helper workspace before assigning resident experts.
  `--plan` reports the reservation as `shared_ffn` in MiB on the helper GPU.
- `MAYA_ERGO_TG_KV_TILE_MIN=8192` uses tiled score/softmax/value kernels for
  ordinary global decode when the layer has at least 8192 KV entries. It
  takes precedence over `MAYA_ERGO_TG_KV_SPLIT_MIN` when eligible. It uses
  the same F16 KV and accumulates in F32, but the reduction order changes
  so results are not bitwise identical. It requires 128-wide heads, at
  most eight query heads per KV head and a configured context no greater
  than 131072. SWA, prefill and batched DSpark verification use their existing paths.

`STAT` exposes the layers using these paths as
`tg_gpuN_graph_layers`, `tg_gpuN_shared_ffn_layers`, `tg_gpuN_load_overlap_layers` and `tg_gpuN_kv_tiled`.

## Monitor

The Web Monitor and terminal dashboard show resident experts separately
from GGUF-backed experts, and display dynamic cache capacity, hot profile
state and the loaded DSpark drafter. The prompt's progress lines include
live expert uploads, cache hits, grouped rows, MXFP8 batches and pipeline
pairs. Decode counters are separate. A missing expert in Ergo is uploaded
from the mapped GGUF and computed on the GPU. These counters do not
distinguish a page-cache hit from a physical disk read.

## Hot expert placement

For Compact and full IQ2_XXS profiles, setup supplies `--reserve-mib 2048`,
`--layer-split auto` and `--expert-residency profile`. Reconfiguration fills
in missing options and preserves values already in the profile. Setup also
enables `--expert-profile-save` for these profiles by default.

Add `--expert-profile-save /path/to/ergo-expert-hot.profile` to the runtime
arguments to record routed experts. The file is saved atomically after a
completed request and, if already present, also used to choose the resident
experts on startup. Add `--expert-profile /path/to/ergo-expert-hot.profile`
instead to load an existing profile without updating it. Use a separate
file per model quant and a single writer per file. The runtime defaults to
no profile file. Existing explicit flags survive reconfiguration in setup.

Ranking gives priority to committed decode counts, breaking ties with
prefill counts and then expert ID. Rejected DSpark target rows do not train
the profile. By default (`--expert-residency balanced`), a loaded profile
chooses the experts but does not change the even distribution of slots
across layers. With `--expert-residency profile`, equally sized expert
slots on each GPU go to the highest-ranked experts across its layers.
Without saved counts, placement stays balanced. Neither mode changes
the device split, cache size, or resident bytes per device.
A model fingerprint prevents reusing unrelated weights and the same
profile can follow its GGUF through a symlink or a different GPU split.
`--plan` reports estimated non-resident references before and after the
redistribution on the saved data. They are not actual uploads and do not
account for the LRU cache or unseen prompts.

Setup configures `--expert-cache-slots 96` by default, reserving up to
96 LRU slots per GPU for
cold expert weights during token-by-token generation. It uses part of the
same expert VRAM budget, so it leaves fewer fixed resident slots and may
increase prefill traffic. The cache keeps the original GGUF bytes and
survives `WRAP` and new requests, but is empty after restart. A GPU that
already fits all its routed weights does not allocate cache slots. `--plan`
shows the real slot count and memory. In the engine log, `expert_static_hits`
and `expert_cache_hits` distinguish fixed and dynamic VRAM hits, and
`expert_stage_mib` counts actual uploads. Set `--expert-cache-slots 0` to
disable the cache. Setup preserves an explicit size on reconfiguration.
The standalone engine defaults to zero when the flag is omitted.

`--prefill-expert-cache-slots 32` reserves 32 of those slots for batched
prefill, leaving 64 for decode with a 96-slot pool. It is off by default
and requires `--prefill-batch` of at least 2. Each GPU ranks its cold
experts by how often they appeared in its last four completed prompt
batches. Unselected weights use the usual staging buffer without evicting
selected weights or the decode cache. Prefill history stays in the process
and is not part of the hot expert profile. The split does not change the
total VRAM budget. `--plan` reports `prefill_slots` and `decode_slots`, and
`pp_cache_hits` counts avoided expert uploads. Setup keeps an explicit
prefill share when reconfiguring the same model.

For numerical comparisons, `--serve --logits-out path.bin` writes one row of
float32 logits in vocabulary order at the end of each completed request.
Use requests with zero output tokens to dump logits at prompt checkpoints.
