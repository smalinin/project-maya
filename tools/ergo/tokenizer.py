"""Ergo's score-priority SPM tokenizer as stored in GGUF (not byte-level BPE)."""
from __future__ import annotations

import heapq
import json
from pathlib import Path
import re

from strata_tokenizer import Tokenizer, _vocab_fingerprint


class ErgoTokenizer(Tokenizer):
    def __init__(self, tokens, scores, types, special_ids, prefix=False):
        if not len(tokens) == len(scores) == len(types):
            raise ValueError("Ergo tokenizer tokens, scores and types must have equal length")
        self.tokens = tokens
        self.scores = scores
        self.token_types = types
        self.ids = {word: i for i, word in enumerate(tokens)}
        if len(self.ids) != len(tokens):
            raise ValueError("duplicate Ergo vocabulary entries")
        self._loaded_fingerprint = _vocab_fingerprint(tokens, self.ids)
        self.special_ids = special_ids
        self.pre = "default"
        self.prefix = prefix
        self.special_tokens = {t: i for i, t in enumerate(tokens) if t and types[i] in (2, 3, 4)}
        self._special_re = self._pattern(self.special_tokens)
        self._always_re = self._pattern(t for t, i in self.special_tokens.items() if types[i] == 4)
        self.byte_ids = [self.ids[f"<0x{x:02X}>"] for x in range(256)]
        # Keep the vocabulary and prompt syntax native. Translate only streamed deltas
        # and the think-end id alias used by the existing Maya response parser.
        aliases = {"<ctrl1>": "<think>", "<ctrl2>": "</think>", "<ctrl3>": "<tool_call>", "<ctrl4>": "</tool_call>"}
        self.aliases = {self.ids[src]: dst for src, dst in aliases.items() if src in self.ids}

    @staticmethod
    def _pattern(literals):
        values = sorted(literals, key=lambda t: -len(t.encode("utf-8")))
        return re.compile("|".join(map(re.escape, values))) if values else None

    @classmethod
    def from_dir(cls, path) -> "ErgoTokenizer":
        data = json.loads((Path(path)/"tokenizer.json").read_text(encoding="utf-8"))
        vocab = json.loads((Path(path)/"ergo_spm.json").read_text(encoding="utf-8"))
        return cls(vocab["tokens"], vocab["scores"], vocab["types"], data["special_ids"], data["add_space_prefix"])

    def _encode_segment(self, text: str) -> list[int]:
        if not text:
            return []
        words = list(("▁" if self.prefix else "") + text.replace(" ", "▁"))
        prev = list(range(-1, len(words)-1))
        nxt = list(range(1, len(words))) + [-1]
        heap = []

        def push(left, right):
            if left < 0 or right < 0:
                return
            joined = words[left] + words[right]
            token = self.ids.get(joined)
            if token is not None:
                heapq.heappush(heap, (-self.scores[token], left, right, len(joined)))

        for i in range(1, len(words)):
            push(i-1, i)
        while heap:
            _, left, right, size = heapq.heappop(heap)
            if not words[left] or not words[right] or nxt[left] != right or len(words[left])+len(words[right]) != size:
                continue
            words[left] += words[right]
            words[right] = ""
            nxt[left] = nxt[right]
            if nxt[right] != -1:
                prev[nxt[right]] = left
            push(prev[left], left)
            push(left, nxt[left])

        out = []
        i = 0
        while i != -1:
            token = self.ids.get(words[i])
            if token is None:
                out.extend(self.byte_ids[b] for b in words[i].encode("utf-8"))
            else:
                out.append(token)
            i = nxt[i]
        return out

    def _native_piece(self, i: int) -> bytes:
        if i < 0 or i >= len(self.tokens):
            raise IndexError("Ergo token id outside the vocabulary")
        token = self.tokens[i]
        if self.token_types[i] == 6:
            return bytes((int(token[3:5], 16),))
        return token.replace("▁", " ").encode("utf-8")

    def token_bytes(self, i: int) -> bytes:
        alias = self.aliases.get(i)
        return alias.encode("utf-8") if alias is not None else self._native_piece(i)

    def decode(self, ids, errors="replace"):
        return b"".join(self._native_piece(i) for i in ids).decode("utf-8", errors=errors)


def check_export(gguf: Path, directory: Path) -> None:
    """Check that the previously exported SPM data belongs to this local GGUF."""
    from gguf_reader import GGUFFile

    m = GGUFFile(gguf).metadata
    specials = {k.removeprefix("tokenizer.ggml.").removesuffix("_token_id"): v for k, v in m.items()
                if k.startswith("tokenizer.ggml.") and k.endswith("_token_id")}
    tok = ErgoTokenizer.from_dir(directory)
    template = (directory/"chat_template.jinja").read_text(encoding="utf-8")
    if (m.get("general.architecture") != "ergo" or tok.tokens != m.get("tokenizer.ggml.tokens")
            or specials != tok.special_ids or tok.prefix or m.get("tokenizer.ggml.add_space_prefix")
            or m.get("tokenizer.ggml.add_bos_token") or m.get("tokenizer.ggml.add_eos_token")
            or template != m.get("tokenizer.chat_template")):
        raise ValueError(f"{directory}: the exported SPM does not match the Magnitude Ergo model")


def write(gguf: Path, output: Path):
    from gguf_reader import GGUFFile

    m = GGUFFile(gguf).metadata
    if m.get("general.architecture") != "ergo" or m.get("tokenizer.ggml.model") != "llama" or \
            m.get("tokenizer.ggml.pre", "default") != "default":
        raise ValueError("expected Ergo's GGUF with the default SPM tokenizer")
    if m.get("tokenizer.ggml.add_space_prefix") or m.get("tokenizer.ggml.add_bos_token") or \
            m.get("tokenizer.ggml.add_eos_token"):
        raise ValueError("this Ergo tokenizer requires disabled implicit space, BOS and EOS")
    specials = {k.removeprefix("tokenizer.ggml.").removesuffix("_token_id"): v for k, v in m.items()
                if k.startswith("tokenizer.ggml.") and k.endswith("_token_id")}
    vocab = {out: m["tokenizer.ggml."+key] for out, key in
             (("tokens","tokens"), ("types","token_type"), ("scores","scores"))}
    template = m["tokenizer.chat_template"]
    if "<ctrl100>" not in template:
        raise ValueError("unrecognized Ergo chat template")
    output.mkdir(parents=True, exist_ok=True)
    (output/"vocab.json").write_text(json.dumps({word:i for i,word in enumerate(vocab["tokens"])},
                                                   ensure_ascii=False,separators=(",",":")),encoding="utf-8")
    (output/"ergo_spm.json").write_text(json.dumps(vocab, ensure_ascii=False, separators=(",",":")), encoding="utf-8")
    (output/"tokenizer.json").write_text(json.dumps({"model":"ergo-spm","special_ids":specials,
                                                         "add_space_prefix":False}), encoding="utf-8")
    (output/"chat_template.jinja").write_text(template,encoding="utf-8")
