"""Index the selected Step-5 GGUF set and export its tokenizer. Weights stay in place."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import struct
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gguf_reader import GGUFFile, BLOCK_GEOMETRY


def role(path: Path) -> str | None:
    try:
        g = GGUFFile(path)
    except (OSError, ValueError, KeyError, struct.error):
        return None
    m = g.metadata
    if m.get("clip.projector_type") == "step3vl" and m.get("clip.vision.projection_dim") == 4096:
        return "vision"
    if m.get("general.architecture") != "step35" or m.get("split.no", 0):
        return None
    names = {t.name for t in g.tensors}
    if "blk.0.attn_norm.weight" in names and m.get("step35.block_count", 0) in (92, 95) \
            and m.get("step35.expert_count") == 352:
        return "model"
    if "blk.0.attn_norm.weight" not in names and m.get("step35.nextn_predict_layers") == 3 \
            and "blk.92.nextn.eh_proj.weight" in names:
        return "drafter"
    return None


def inspect(first: Path, drafter: Path | None = None, vision: Path | None = None) -> tuple[dict, dict]:
    """The catalog of original file offsets, with no reads of tensor payloads."""
    root = GGUFFile(first)
    m = root.metadata
    if role(first) != "model":
        raise ValueError(f"{first.name}: select the first Step-5 GGUF")
    count = int(m.get("split.count", 1))
    match = re.fullmatch(r"(.*)-00001-of-(\d{5})\.gguf", first.name)
    if count > 1 and (not match or count != int(match[2]) or count > 99999):
        raise ValueError("the Step-5 shard name does not match split.count")
    files = [first] if count == 1 else [
        first.with_name(f"{match[1]}-{i:05d}-of-{count:05d}.gguf") for i in range(1, count+1)]
    tensors = {}
    stats = []
    for i, f in enumerate(files):
        g = root if i == 0 else GGUFFile(f)
        if g.metadata.get("split.count", 1) != count or g.metadata.get("split.no", 0) != i:
            raise ValueError(f"{f.name}: wrong split metadata")
        st = f.stat()
        stats.append({"path": str(f), "size": st.st_size, "mtime_ns": st.st_mtime_ns})
        for t in g.tensors:
            k, _ = BLOCK_GEOMETRY.get(t.type_name, (0, 0))
            size = t.expected_bytes()
            if not k or not size or not t.shape or t.shape[0] % k or \
                    any(d < 1 for d in t.shape) or t.type_name not in (
                        "F32", "F16", "BF16", "Q8_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "IQ2_XXS", "IQ3_S"):
                raise ValueError(f"{f.name}: {t.name} has an unsupported type or shape ({t.type_name})")
            offset = g.data_start+t.offset
            if offset+size > st.st_size or t.name in tensors:
                raise ValueError(f"{f.name}: {t.name} is truncated or duplicated")
            tensors[t.name] = {"file": i, "type": t.type_name, "shape": t.shape, "offset": offset, "bytes": size}
    trunk = m["step35.block_count"]-m.get("step35.nextn_predict_layers", 0)
    if trunk != 92 or sum(".indexer." in n for n in tensors) != 161:
        raise ValueError("the Step-5 model is missing its CSA indexer tensors")
    embedded = all(f"blk.{i}.nextn.eh_proj.weight" in tensors for i in range(trunk,trunk+3))
    if drafter and role(drafter) != "drafter":
        raise ValueError("select the separate Step-5 MTP GGUF")
    if vision and role(vision) != "vision":
        raise ValueError("select a Step-5 Step3VL projector with a 4096-wide output")
    return ({"arch": "step35", "trunk": trunk, "embedded_mtp": embedded, "files": stats,
             "drafter": str(drafter) if drafter else None, "vision": str(vision) if vision else None,
             "geometry": {k[7:]: v for k,v in m.items() if k.startswith("step35.")},
             "tensors": tensors}, m)


def write(first: Path, out: Path, drafter: Path | None = None, vision: Path | None = None) -> dict:
    first = first.absolute()
    if "\n" in str(first) or "\r" in str(first):
        raise ValueError("newline in the GGUF filename")
    index, m = inspect(first, drafter, vision)
    tokens = m["tokenizer.ggml.tokens"]
    pre = m["tokenizer.ggml.pre"]
    if m["tokenizer.ggml.model"] != "gpt2" or pre not in ("deepseek-v3","deepseek3"):
        raise ValueError(f"unsupported Step-5 tokenizer {pre}")
    if len(set(tokens)) != len(tokens):
        raise ValueError("the Step-5 vocabulary contains duplicate strings")
    vocab = {s:i for i,s in enumerate(tokens)}
    kind = m.get("tokenizer.ggml.token_type") or [1]*len(tokens)
    token_meta = {"pre":"deepseek3","special_ids":{
        k.removeprefix("tokenizer.ggml.").removesuffix("_token_id"):int(m[k])
        for k in m if k.startswith("tokenizer.ggml.") and k.endswith("_token_id")}}
    # HF uses generation tags only to build assistant masks. Maya renders the text.
    template = re.sub(r"{%(-?)\s*(?:end)?generation\s*(-?)%}", r"{#\1 generation \2#}", m["tokenizer.chat_template"])
    bos = token_meta["special_ids"].get("bos", -1)
    if 0 <= bos < len(tokens):
        template = "{% set bos_token = " + json.dumps(tokens[bos], ensure_ascii=False) + " %}" + template
    data = {"sources.json":json.dumps(index,ensure_ascii=False,indent=1),
            "tokenizer/vocab.json":json.dumps(vocab,ensure_ascii=False),
            "tokenizer/merges.txt":"\n".join(m["tokenizer.ggml.merges"]),
            "tokenizer/token_type.json":json.dumps(kind),
            "tokenizer/tokenizer.json":json.dumps(token_meta),
            "tokenizer/chat_template.jinja":template,
            "model.txt":str(first)+"\n"}
    for name,value in data.items():
        dest=out/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",dir=dest.parent,delete=False) as f:
            tmp=Path(f.name)
            f.write(value)
        try:
            tmp.replace(dest)
        finally:
            tmp.unlink(missing_ok=True)
    return index


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--drafter",type=Path)
    p.add_argument("--vision",type=Path)
    a=p.parse_args()
    try:
        pack=write(a.model,a.out,a.drafter,a.vision)
    except (OSError,ValueError,TypeError,KeyError,struct.error) as e:
        p.exit(1,f"Step-5 pack: {e}\n")
    print(f"Step-5: {len(pack['tensors'])} tensors, {len(pack['files'])} source files")


if __name__=="__main__":
    main()
