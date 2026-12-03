"""Step-5 experimental kernel regression. Requires NumPy and llama.cpp's gguf-py."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import gguf
import numpy as np


def fixture(path: Path):
    w = gguf.GGUFWriter(path, "step35")
    rng = np.random.default_rng(42)
    e, h, k, d = 256, 64, 4, 192
    geometry = {
        "block_count": 1, "context_length": 8192, "embedding_length": e, "feed_forward_length": e,
        "attention.head_count": h, "attention.head_count_kv": k, "attention.sliding_window": 512,
        "attention.key_length": d, "attention.value_length": d, "rope.dimension_count": 64,
        "rope.dimension_count_swa": d,
    }
    for name, value in geometry.items():
        w.add_uint32("step35." + name, value)
    w.add_sliding_window_pattern([False])
    w.add_float32("step35.rope.freq_base", 1e7)
    w.add_float32("step35.attention.layer_norm_rms_epsilon", 1e-5)
    w.add_tokenizer_model("no_vocab")

    def add(name, shape, constant=None, q8=False):
        x = rng.normal(0, .01, shape).astype(np.float32) if constant is None else np.full(shape, constant, np.float32)
        if q8:
            qt = gguf.GGMLQuantizationType.Q8_0
            w.add_tensor(name, gguf.quantize(x, qt), raw_dtype=qt)
        else:
            w.add_tensor(name, x)

    add("token_embd.weight", (64, e))
    add("output.weight", (64, e))
    add("output_norm.weight", (e,), 1)
    for name, width, inner in [
        ("attn_q", h*d, e), ("attn_k", k*d, e), ("attn_v", k*d, e), ("attn_output", e, h*d),
        ("attn_gate", h, e), ("ffn_gate", e, e), ("ffn_up", e, e), ("ffn_down", e, e),
        ("indexer.q_proj", 4096, e), ("indexer.k_proj", 256, e), ("indexer.z_proj", 256, e), ("indexer.proj", 16, e),
    ]:
        add(f"blk.0.{name}.weight", (width, inner), q8=name in {"attn_q", "attn_k", "attn_v"})
    for name, width, value in [
        ("attn_norm.weight", e, 1), ("ffn_norm.weight", e, 1), ("attn_q_norm.weight", d, 1), ("attn_k_norm.weight", d, 1),
        ("indexer.q_norm.weight", 256, 0), ("indexer.k_norm.weight", 256, 1),
        ("indexer.k_norm.bias", 256, 0), ("attn_ssmax_s", h, 0),
    ]:
        add(f"blk.0.{name}", (width,), value)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def check(exe: Path):
    def prompt(n):
        return ",".join(str(1 + i % 60) for i in range(n))

    requests = [
        f"GEN 22 graphs=0 indexed=0 {prompt(19)}",
        f"GEN 22 graphs=1 indexed=0 {prompt(19)}",
        f"GEN 0 {prompt(95)}",  # grows the attention scratch without using a graph
        f"GEN 22 graphs=1 indexed=0 {prompt(19)}",
        f"GEN 6 graphs=0 indexed=0 fused=0 {prompt(4219)}",
        f"GEN 6 graphs=1 indexed=1 fused=1 {prompt(4219)}",
    ]
    # Identical prompts and no WRAP within this group. Only effective changes
    # to the two attention paths should invalidate the prefix.
    prefix_requests = [
        f"GEN 0 {prompt(8)}",
        f"GEN 0 indexed=1 {prompt(8)}",
        f"GEN 0 indexed=1 fused=0 {prompt(8)}",
        f"GEN 0 indexed=1 fused=1 {prompt(8)}",
        f"GEN 0 indexed=1 fused=1 {prompt(8)}",
        f"GEN 0 indexed=1 {prompt(8)}",
        f"GEN 0 {prompt(8)}",
    ]
    text = "\nWRAP\n".join([*requests, "\n".join(prefix_requests)]) + "\nQUIT\n"
    with TemporaryDirectory() as directory:
        model = Path(directory) / "fast.gguf"
        fixture(model)
        for kv in ("f16", "q8"):
            args = [str(exe), "--model", str(model), "--gpus", "0", "--max-context", "8192", "--chunk", "48", "--kv", kv]
            # Indexed attention must not change Dense or short CSA prefill.
            short_logits = []
            for mode in ("csa", "dense"):
                dump = Path(directory) / f"{mode}-short.logits"
                short = subprocess.run([*args, "--attention-mode", mode, "--indexed-attention",
                                        "--ids", prompt(19), "--gen", "0", "--dump-logits", str(dump)],
                                       capture_output=True, text=True, timeout=30, check=True)
                assert "ERR " not in short.stdout and " indexed_calls=0 " in short.stdout, short.stdout
                short_logits.append(dump.read_bytes())
            assert len(short_logits[0]) == 64 * 4 and short_logits[0] == short_logits[1]
            p = subprocess.run(args, input=text, capture_output=True, text=True, timeout=100, check=True)
            assert "ERR " not in p.stdout, p.stdout + p.stderr
            batches = p.stdout.split("DONE ")[:-1]
            assert len(batches) == len(requests) + len(prefix_requests), p.stdout
            done = [line.split() for line in p.stdout.splitlines() if line.startswith("DONE ")]
            reuse = [int(line[8]) for line in done[len(requests):]]
            assert reuse == [0, 0, 8, 0, 8, 0, 0], reuse

            def tokens(batch):
                return [int(line.split()[1]) for line in batch.splitlines() if line.startswith("T ")]

            def stats(batch):
                line = [line for line in batch.splitlines() if line.startswith("STAT ")][-1]
                return {k: float(v) for k, v in (x.split("=", 1) for x in line.split()[1:])}

            assert tokens(batches[0]) == tokens(batches[1]) == tokens(batches[3]), p.stdout
            assert tokens(batches[4]) == tokens(batches[5]), p.stdout
            assert stats(batches[1])["graph_replays"] > 0 and stats(batches[3])["graph_replays"] > 0, p.stdout
            assert stats(batches[5])["fused_batches"] > 0 and stats(batches[5])["indexed_calls"] > 0, p.stdout
            print(f"{kv}: graph replay, scratch resize, fused CSA, indexed attention and prefix invalidation passed")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True, type=Path)
    check(parser.parse_args().exe.resolve())
