# Full Hy4 tuning

These settings affect `maya-hy4-full` only. Put them in a launch profile's `env` object.

| Setting | What it does |
|---|---|
| `HY4_TG_SPLIT=auto` | On a multi-GPU layer split with CPU-lane misses, collects 24 decode windows the first time and tries nearby boundaries on the next start. The estimate uses per-layer window time, CPU misses, measured PCIe handoffs and observed routes blended with the hot profile. It preserves at least 98% of the original expert slots, refuses a significant estimated loss in hits, and keeps the existing split if the estimated improvement is under three percent. This is a recommendation based on sampled traffic, not a benchmark of every candidate. An explicit `--layer-split` takes precedence. |
| `HY4_TG_SPLIT=measure` | Replaces the calibration after a new sample and keeps the normal runtime split for that start. The default file is `tg-split.txt` inside the pack. Override it with `HY4_TG_SPLIT_FILE`. The timing run introduces barriers during its sample, so benchmark a subsequent start. |
| `HY4_TG_GRAPHS=1` | On CUDA, captures the main model's FFN for eligible fully resident layers and the resident routed expert kernels for mixed layers. The CPU miss path, hot profile updates, and DFly2's own CUDA graph stay separate. Used for widths 1 through 8 in serial target execution, including DFly2 verification. |
| `HY4_PREFILL_EXPERT_TRACE=1` | Logs the bytes staged from the host, repeated expert requests, and bytes reused in VRAM per GPU in the multi-GPU prompt pipeline. Does not reserve VRAM by itself. |
| `HY4_PREFILL_EXPERT_CACHE_MIB=384` | Reserves up to this many MiB per GPU for previously staged experts, with independent slots per layer. Kernels run the same grouped passes in the same order. The extra allocation can leave less VRAM for permanent expert slots. Measure the impact on prefill and on token generation before enabling it in a regular profile. |

These optimizations are opt-in. Measure generation separately from prompt processing. Use the same context, quant, GPU order, prompts and drafter, compare warm runs, and check latency as well as mean throughput.

For an exact-output check, `HY4_PREFILL_EXPERT_BYPASS=1` bypasses reuse while keeping the same reservation and layer layout.
`HY4_LOGIT_HASH_PIPELINE=1` allows the prompt pipeline in a run with `HY4_LOGIT_HASH=1`.
