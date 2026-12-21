#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
"""Extract the NemoChonk Tekken tokenizer and chat template from its GGUF into a Maya tokenizer directory.

The pack is what serve/server.py reads (vocab.json, merges.txt, token_type.json, tokenizer.json, chat_template.jinja).
The Tekken "tekken-num3" pre-tokenizer is implemented by tools/strata_tokenizer.py (shared with the server); the
template's bos_token / eos_token variables are written as the vocabulary's literal <s> / </s> tokens, because the
server's generic template renderer does not pass tokenizer variables.

usage: python3 tools/nemochonk_extract_tokenizer.py <model.gguf> <out_dir>
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from gguf_reader import GGUFFile  # noqa: E402


def _flash_template(gguf: pathlib.Path, md: dict) -> str:
    # Setup links the GGUF into Maya-data. The original weights may have a sidecar of their own.
    external = gguf.parent / "chat_template.jinja"
    if not external.is_file():
        external = gguf.resolve().parent / "chat_template.jinja"
    if external.is_file():
        tpl = external.read_text(encoding="utf-8")
    elif md.get("tokenizer.chat_template"):
        tpl = md["tokenizer.chat_template"]
    else:
        # Some Flash conversions omit both templates. Check the control tokens used by the Preview format.
        tokens = md["tokenizer.ggml.tokens"]
        markers = {1: "<s>", 2: "</s>", 3: "[INST]", 4: "[/INST]", 5: "[AVAILABLE_TOOLS]",
                   6: "[/AVAILABLE_TOOLS]", 7: "[TOOL_RESULTS]", 8: "[/TOOL_RESULTS]", 9: "[TOOL_CALLS]",
                   10: "[IMG]", 17: "[SYSTEM_PROMPT]", 18: "[/SYSTEM_PROMPT]", 32: "[ARGS]",
                   34: "[THINK]", 35: "[/THINK]", 36: "[MODEL_SETTINGS]", 37: "[/MODEL_SETTINGS]"}
        if any(i >= len(tokens) or tokens[i] != marker for i, marker in markers.items()):
            raise ValueError("Incompatible Flash control tokens. Supply chat_template.jinja beside the GGUF")
        tpl = (pathlib.Path(__file__).parent / "nemochonk" / "flash_chat_template.jinja").read_text(encoding="utf-8")
    if not isinstance(tpl, str) or "MODEL_SETTINGS" not in tpl or "[INST]" not in tpl:
        raise ValueError("Flash requires a compatible chat_template.jinja beside the GGUF or in its metadata")
    return tpl


def extract(gguf: pathlib.Path, out: pathlib.Path, *, flash: bool = False) -> None:
    md = GGUFFile(gguf).metadata
    toks = md["tokenizer.ggml.tokens"]
    if flash:
        flash_tpl = _flash_template(gguf, md)
    merges = md["tokenizer.ggml.merges"]
    out.mkdir(parents=True, exist_ok=True)
    types = md.get("tokenizer.ggml.token_type") or []
    (out / "vocab.json").write_text(json.dumps({t: i for i, t in enumerate(toks)}, ensure_ascii=False), encoding="utf-8")
    (out / "merges.txt").write_text("\n".join(merges), encoding="utf-8")
    (out / "token_type.json").write_text(json.dumps(types), encoding="utf-8")
    special = {}
    for key, short in (("bos_token_id", "bos"), ("eos_token_id", "eos"), ("unknown_token_id", "unk"),
                       ("padding_token_id", "pad")):
        k = "tokenizer.ggml." + key
        if k in md:
            special[short] = int(md[k])
    cfg = {
        "model": "gpt2",
        "pre": md.get("tokenizer.ggml.pre", "tekken-num3"),
        "vocab_size": len(toks),
        "n_merges": len(merges),
        "special_ids": special,
        "add_bos_token": bool(md.get("tokenizer.ggml.add_bos_token", True)),
        "add_eos_token": bool(md.get("tokenizer.ggml.add_eos_token", False)),
        "ignore_merges": True,
        "pre_pattern": r"[^\r\n\p{L}\p{N}]?(?:(?=[\p{L}\p{M}])(?:[^a-z]))*(?:(?=[\p{L}\p{M}])(?:[^A-Z]))+"
                       r"|[^\r\n\p{L}\p{N}]?(?:(?=[\p{L}\p{M}])(?:[^a-z]))+(?:(?=[\p{L}\p{M}])(?:[^A-Z]))*"
                       r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*"
                       r"|\s*[\r\n]+|\s+(?!\S)|\s+",
        "pre_pattern_source": ".ref/llama.cpp src/llama-vocab.cpp LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3",
    }
    (out / "tokenizer.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    tpl_md = md.get("tokenizer.chat_template", "")
    tpl_file = pathlib.Path(__file__).resolve().parent / "nemochonk" / "chat_template.jinja"
    if flash:
        tpl = flash_tpl
    elif isinstance(tpl_md, str) and "MODEL_SETTINGS" in tpl_md:
        tpl = tpl_md
    elif tpl_file.is_file():
        tpl = tpl_file.read_text(encoding="utf-8")
    else:
        tpl = tpl_md if isinstance(tpl_md, str) else ""
        # ChatTemplate.render passes bos_token / eos_token for NemoChonk templates; only rewrite unknown legacy ones.
        if tpl:
            bos_id, eos_id = special.get("bos"), special.get("eos")
            if bos_id is not None and bos_id < len(toks):
                tpl = tpl.replace("bos_token", "'" + toks[bos_id] + "'")
            if eos_id is not None and eos_id < len(toks):
                tpl = tpl.replace("eos_token", "'" + toks[eos_id] + "'")
    (out / "chat_template.jinja").write_text(tpl, encoding="utf-8", newline="\n")
    print(f"wrote {out}: {len(toks)} tokens, {len(merges)} merges, special_ids {special}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf", type=pathlib.Path)
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("--flash", action="store_true")
    a = ap.parse_args()
    extract(a.gguf, a.out, flash=a.flash)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
