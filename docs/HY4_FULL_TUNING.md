# Full Hy4 tuning

These settings affect `maya-hy4-full` only. Put them in a launch profile's `env` object.

## Token generation

The full model selects these paths automatically. Set a variable to `0` to compare with the previous implementation. Restart the engine between runs. Neither the attention selection count nor the model's expert count changes.

| Setting | Default behavior |
|---|---|
| `HY4_TG_CPU_ROWS` | On 9–16 CPU threads, 6144 × 2048 IQ3_XXS experts use 96 gate/up rows per job for a single token with one or two groups, or 64 rows for multiple tokens with two or three groups. Other cases keep the fused 256-row jobs. The smaller jobs quantize the complete activation afterwards with the original Q8_K scales. Use `64`, `96`, or `128` to force a job size on this shape. |
| `HY4_TG_OVERLAP` | Mixed layers queue resident experts while the CPU route copy is in flight. They write directly to the FFN output buffer and skip the CPU contribution when every selected expert is resident. GPU fetch, tensor parallel execution and the prompt pipeline keep their existing scheduling. |
| `HY4_TG_IQ3` | CUDA uses specialized gate/up and down kernels for two or three IQ3_XXS verification rows. For eight routed experts the intermediate Q8 conversion skips the unused half of each token's 16-slot buffer. |
| `HY4_TG_Q5_ROWS` | CUDA processes two matrix rows per warp for the Q5_K query and output projections at widths 2–4. Use `1` for one row per warp with the width-specific kernels, `2` for the default. |
| `HY4_TG_ATTN` | With indexed Q8 KV at or beyond the indexer's selection count, the 64-head CUDA kernel prefetches the next tile into registers. It uses 8 heads per block for one or two tokens and 16 for wider windows. Use `8` or `16` to force either variant. The DFly2 attention layers and short prefixes keep the existing path. |

For a repeatable decode comparison use a fixed prompt, the same initial expert placement, greedy decoding and `HY4_DFLY_ADAPT=0`. Record accepted and offered tokens separately from target throughput. Compare logits on the same prefix before comparing timings.

## Optional tuning

| Setting | What it does |
|---|---|
| `HY4_TG_SPLIT=auto` | On a multi-GPU layer split with CPU-lane misses, collects 24 decode windows the first time and tries nearby boundaries on the next start. The estimate uses per-layer window time, CPU misses, measured PCIe handoffs and observed routes blended with the hot profile. It preserves at least 98% of the original expert slots, refuses a significant estimated loss in hits, and keeps the existing split if the estimated improvement is under three percent. This is a recommendation based on sampled traffic, not a benchmark of every candidate. An explicit `--layer-split` takes precedence. |
| `HY4_TG_SPLIT=measure` | Replaces the calibration after a new sample and keeps the normal runtime split for that start. The default file is `tg-split.txt` inside the pack. Override it with `HY4_TG_SPLIT_FILE`. The timing run introduces barriers during its sample, so benchmark a subsequent start. |
| `HY4_TG_GRAPHS=1` | On CUDA, captures the main model's FFN for eligible fully resident layers and the resident routed expert kernels for mixed layers. The CPU miss path, hot profile updates, and DFly2's own CUDA graph stay separate. Used for widths 1 through 8 in serial target execution, including DFly2 verification. |
| `HY4_PREFILL_EXPERT_TRACE=1` | Logs the bytes staged from the host, repeated expert requests, and bytes reused in VRAM per GPU in the multi-GPU prompt pipeline. Does not reserve VRAM by itself. |
| `HY4_PREFILL_EXPERT_CACHE_MIB=384` | Reserves up to this many MiB per GPU for previously staged experts, with independent slots per layer. Kernels run the same grouped passes in the same order. The extra allocation can leave less VRAM for permanent expert slots. Measure the impact on prefill and on token generation before enabling it in a regular profile. |

Measure generation separately from prompt processing. Use the same context, quant, GPU order, prompts and drafter, compare warm runs, and check latency as well as mean throughput.

For an exact-output check, `HY4_PREFILL_EXPERT_BYPASS=1` bypasses reuse while keeping the same reservation and layer layout.
`HY4_LOGIT_HASH_PIPELINE=1` allows the prompt pipeline in a run with `HY4_LOGIT_HASH=1`.
