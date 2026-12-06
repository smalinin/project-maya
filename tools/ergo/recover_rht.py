"""Recover a Magnitude Ergo RHT256 sidecar from a verified unrotated Ergo GGUF.

Optional dependencies (only for this tool): numpy, gguf. Both input models must
be different encodings of the same checkpoint and have the same expert order.
The generator samples experts and does not rewrite either model.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType, dequantize

from gguf_reader import BLOCK_GEOMETRY, GGUFFile

ROUTED = re.compile(r"blk\.\d+\.ffn_(up|down)_exps(?P<basis>\.rht256)?\.weight")
ROWS = 128
GROUPS = (
    ((0, 80), (11, 151), (101, 317), (150, 1024), (238, 333), (250, 2048)),
    ((1, 600), (29, 847), (81, 172), (116, 900), (199, 1212), (255, 1277)),
    ((9, 1151), (37, 321), (129, 1568), (233, 2816)),
)


def index(first: Path, rotated: bool):
    root = GGUFFile(first)
    meta = root.metadata
    if meta.get("general.architecture") != "ergo":
        raise ValueError(f"{first}: not an Ergo GGUF")
    kind = meta.get("magnitude.input_basis.kind")
    if rotated:
        if kind != "rht256" or meta.get("magnitude.input_basis.version") != 1:
            raise ValueError(f"{first}: not a supported Magnitude RHT256 GGUF")
    elif kind is not None:
        raise ValueError(f"{first}: the reference must not be rotated")
    count = meta.get("split.count", 1)
    parts = [root]
    if count > 1:
        m = re.fullmatch(r"(.*)-00001-of-(\d{5})\.gguf", first.name)
        if not m or int(m[2]) != count or count > 99999:
            raise ValueError(f"{first}: expected the first GGUF shard")
        parts += [GGUFFile(first.with_name(f"{m[1]}-{i:05d}-of-{count:05d}.gguf"))
                  for i in range(2, count + 1)]
    tensors = {}
    for i, part in enumerate(parts):
        if (part.metadata.get("split.count", 1), part.metadata.get("split.no", 0)) != (count, i):
            raise ValueError(f"{part.path}: inconsistent shard metadata")
        for t in part.tensors:
            m = ROUTED.fullmatch(t.name)
            if not m or bool(m["basis"]) != rotated:
                continue
            key = t.name.replace(".rht256.", ".")
            if key in tensors or len(t.shape) != 3 or not t.shape[0] or t.shape[0] % 256:
                raise ValueError(f"{t.name}: duplicate tensor or unsupported shape")
            dims = BLOCK_GEOMETRY.get(t.type_name)
            size = t.expected_bytes()
            offset = part.data_start + t.offset
            if (not dims or not size or t.shape[0] % dims[0]
                    or size + offset > part.path.stat().st_size):
                raise ValueError(f"{t.name}: unsupported storage or truncated expert weights")
            row_bytes = t.shape[0] // dims[0] * dims[1]
            tensors[key] = (part.path, offset, t, row_bytes, size)
    if not tensors:
        raise ValueError(f"{first}: no matching expert matrices")
    return meta, tensors


def rows(ref, expert, start, count):
    path, offset, t, stride, _ = ref
    with path.open("rb") as f:
        f.seek(offset + (int(expert) * t.shape[1] + int(start)) * stride)
        data = f.read(count * stride)
    codes = np.frombuffer(data, np.uint8).reshape(count, stride)
    return dequantize(codes, GGMLQuantizationType(t.type_id)).reshape(count, -1, 256)


def hadamard(values):
    out = values.copy()
    for i in (1, 2, 4, 8, 16, 32, 64, 128):
        chunks = out.reshape(*values.shape[:-1], -1, 2, i)
        a, b = chunks[..., 0, :].copy(), chunks[..., 1, :].copy()
        chunks[..., 0, :] = a + b
        chunks[..., 1, :] = a - b
    return out / 16


def evidence(ref, target, locations, count):
    _, _, t, _, _ = target
    scores = np.zeros((t.shape[0] // 256, 256), dtype=np.float64)
    for expert, start in locations:
        a = rows(ref, expert, start, count)
        b = hadamard(rows(target, expert, start, count))
        norm = np.sqrt(np.sum(a * a, axis=0, dtype=np.float64) * np.sum(b * b, axis=0, dtype=np.float64))
        scores += np.sum(a * b, axis=0, dtype=np.float64) / np.maximum(norm, 1e-36)
    return scores


def mask(ref, target):
    _, _, t, _, _ = target
    _, outputs, experts = t.shape
    count = min(ROWS, outputs)
    if experts == 256 and outputs >= 2944:
        train, confirm, hold = (evidence(ref, target, group, count) for group in GROUPS)
        if (np.all(np.isfinite(train)) and np.all(abs(train) >= .5)
                and np.all(abs(confirm) >= .5) and np.all(abs(hold) >= .25)
                and np.array_equal(train < 0, confirm < 0) and np.array_equal(train < 0, hold < 0)):
            return train < 0
    # Unusually sparse channels can be unusable in most experts. Broaden the
    # sample, then require agreement between independent odd/even expert sets.
    rng = np.random.default_rng(41350)
    locations = list(zip(rng.permutation(experts), rng.integers(0, max(1, outputs-count), size=experts)))
    a, b = (evidence(ref, target, locations[j::2], count) for j in (0, 1))
    if (not np.all(np.isfinite(a+b)) or not np.array_equal(a < 0, b < 0)
            or np.any(abs(a) < .75) or np.any(abs(b) < .75)):
        raise ValueError(f"{t.name}: independent samples do not establish all rotation signs")
    return (a + b) < 0


def fingerprint(target):
    path, offset, _, _, n = target
    with path.open("rb") as f:
        f.seek(offset)
        data = f.read(min(4096, n))
    h = 0xcbf29ce484222325
    for byte in data:
        h = ((h ^ byte) * 0x100000001b3) & ((1 << 64) - 1)
    return f"{h:016x}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("magnitude", type=Path, help="first shard of the rotated Magnitude GGUF")
    parser.add_argument("reference", type=Path, help="first shard of the matching unrotated Ergo GGUF")
    parser.add_argument("output", type=Path, help="new .rht256 file")
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error("output already exists")
    meta, rotated = index(args.magnitude, True)
    ref_meta, ordinary = index(args.reference, False)
    checks = ("ergo.block_count", "ergo.embedding_length", "ergo.expert_count",
              "ergo.expert_feed_forward_length", "tokenizer.ggml.tokens")
    if any(meta.get(k) != ref_meta.get(k) for k in checks):
        raise SystemExit("The reference is not compatible with this Ergo GGUF")
    seed = meta.get("magnitude.input_basis.seed")
    if not isinstance(seed, int) or not 0 <= seed < 2**64:
        raise SystemExit("Missing or invalid RHT256 seed")
    lines = [f"MAYA-ERGO-RHT256 1 {seed}"]
    for key, target in rotated.items():
        ref = ordinary.get(key)
        t = target[2]
        if ref is None or t.shape != ref[2].shape:
            raise SystemExit(f"{key}: no expert with matching shape in the reference")
        bits = np.packbits(mask(ref, target).flatten(), bitorder="little").tobytes().hex()
        lines.append(f"{t.name} {fingerprint(target)} {bits}")
    with args.output.open("x", encoding="ascii") as f:
        f.write("\n".join(lines) + "\n")
    print(f"{args.output}: validated signs for {len(rotated)} expert matrices")


if __name__ == "__main__":
    main()
