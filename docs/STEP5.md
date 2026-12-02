# Step-5 Preview

Maya builds a separate CUDA engine, **maya-step5**, for Step-5 Preview. The tested starting point is the local eight-part IQ3_M-AntirezLike-AttnQ8_0-MTPQ6_K GGUF set. The file's architecture key is step35. Its Step-5 CSA indexer and geometry distinguish it from Step3.5.

Use the Step-5 Preview row in setup and choose **Add downloaded model**. Select the first shard of one quant, an optional MTP-only GGUF and one optional Step3VL projector. Link files indexes the original GGUFs and keeps them in place.

Example setup on this host:

    ./maya.sh --setup --model step5 --model-dir /home/sergei/.models/smalinin/Step-5-Preview/ --gpus 0,1,2,3,4,5 --context 32768 --no-start

Use the generated run script once setup has written the profile. The profile keeps the engine, pack, GPU order, context, KV type and drafting options in JSON. The setup starts with drafting off unless selected. The Models page can change KV and drafting separately. Setup with --drafting measure adds a calibration prompt
to the pack. The runtime compares zero to three draft tokens at the same placement and selects drafting only
when it improves generation by at least 5% in the paired trials. This measures a short prompt on the selected
hardware, so its result can differ from a long live workload.

## Engine options

| Option | Default | Effect |
| --- | --- | --- |
| --pack DIR | | Pack from tools/step5/pack_gguf.py, including the tokenizer |
| --model FIRST.gguf | | Open the source sharded GGUF directly, instead of --pack |
| --check | | Validate the model metadata and tensor extents without opening CUDA |
| --plan | | Report GPU layer boundaries, cache/weight budget and CPU experts before allocating weights |
| --max-context N | 32768 | Number of token positions |
| --chunk N | 128 | Prefill microbatch size |
| --kv f16 or q8 | f16 | Main K and V format, separate from weight quantization |
| --drafting off, mtp or auto | off | Target only, fixed MTP, or paired calibration |
| --draft N | 3 | Maximum of 1–3 proposed tokens per round |
| --drafter FILE.gguf | | Select an external single-file Step-5 MTP head set |
| --cpu-threads N | half the logical CPUs | CPU expert workers |
| --reserve-mib N | 1024 | Per GPU reserve beyond the planned buffers |
| --profile FILE | pack/expert-hot.bin | Expert counts for initial residency and future runs |
| --no-learn | | Keep initial expert placement without updating the profile |
| --no-prefill-pipeline | | Process one prompt microbatch at a time across the devices |
| --separate-experts | | Use separate expert matvecs in place of grouped kernels |
| --no-route-overlap | | Use blocking route downloads instead of CUDA events and a bounded pinned host buffer |
| --adaptive-mtp | off | Adapt the draft width within 1–`--draft` during each request. Requires MTP. |
| --fused-csa | off | Use the tensor-core score/reduction kernel for long CSA prefill batches (32 or more queries). |
| --indexed-attention | off | Use the indexed tensor-core kernel for 192-wide GQA16, including asynchronous Q8 KV loads. |
| --cuda-graphs | off | Capture Q8 Q/K/V projection and normalization for one to four decode rows. |


The CUDA engine maps quantized weights in place, reserves cache/working memory, and splits contiguous layers over the selected cards. Remaining experts are computed from the mapped CPU weights. The profile identifies the target files and their timestamps. The runtime starts from the saved counts and can promote hotter experts during generation. Prompt pipelining runs two chunks across separate devices when MTP is off. Grouped prefill uses different intermediate precision from separate expert calls. Use the same expert path and chunk size when comparing greedy answers. MTP uses its own per-head cache, so the trunk commits only tokens accepted by verification.

The image encoder uses the Step3VL patch and overview markers and sends its F32 embeddings to the Step-5 engine. Setup defaults to the CPU encoder so the text model can keep more experts in GPU memory. The CUDA vision build supports both local projectors, BF16 and Q8_0. To keep the projector on the first selected GPU, set `"gpu": true` and `"resident": true` in the profile's vision section. It warms up before the text model plans its use of the remaining VRAM. The text engine handles causal position numbering for the embedding rows.

The GGUF advertises a 1M context. Treat that as a model metadata limit. Use the memory preflight before raising context. The first path is CUDA on Ampere/Ada with one conversation and layer splitting. Context shifting, tensor parallel and HIP are not part of this port's first pass.

## Experimental paths

The paths above are opt-in. The indexed kernel uses half-precision tiles with FP32 accumulators, so it
can change individual logits and greedy words. It stages the selected Q8 rows without making a full
dequantized copy of the cache. Unsupported head layouts use the existing direct path. The QKV graphs do
not capture the full model or its CPU routing. A scratch-buffer resize invalidates captured graphs.

Adaptive MTP starts each request at the configured maximum, shortens on poor acceptance and probes an
extra token after four fully accepted drafts. The target still verifies each token. EOS, cancellation
and a draft shortened by the remaining budget do not change the acceptance policy. Startup calibration
continues to compare fixed widths, and the selected width becomes the adaptive cap.

The engine's local protocol accepts `adaptive=0|1`, `fused=0|1`, `indexed=0|1` and `graphs=0|1` per GEN
request. The STAT counters show actual kernel use, graph replays and draft-width changes. This permits
paired tests without loading the model twice.

## Checks

- tools/step5/check_synthetic.py compares the synthetic CUDA forward against NumPy and checks F16/Q8_0, two GPUs, MTP and prompt replacement. It uses the GGUF Python writer and NumPy.
- step5_csa_test checks stable region selection, ties, four provider groups and compression on CUDA.
- step5_plan_test checks contiguous six-device placement on the host.
- tools.test_setup_step5 checks local links, native engine selection and profile settings.
