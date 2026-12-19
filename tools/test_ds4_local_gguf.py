"""Selected DeepSeek GGUF companions: source offsets, tap conventions, cache changes and config round trip."""
import json
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools"), str(ROOT / "tools/ds4")]
import maya
from tools.ds4 import pack_gguf as PG
from tools.test_mm3_pack_gguf import gguf


def files(root, vision_type=30, checkpoint_taps=True, external_engram=False):
    root.mkdir(exist_ok=True)
    d = 64
    common = {"embedding_length": d, "attention.head_count": 4, "attention.key_length": 16,
              "attention.q_lora_rank": 32, "attention.output_group_count": 2, "attention.output_lora_rank": 16,
              "expert_feed_forward_length": 64, "hyper_connection.count": 4}
    kv = {"general.architecture": (8, "deepseek41"), "tokenizer.ggml.tokens": (9, (8, ["a", "b", "c", "d"]))}
    native = {**common, "block_count": 3, "attention.compress_ratios": [0, 0, 0], "engram.layer_ids": [1],
              "engram.head_count": 1, "engram.key_length": 32, "engram.max_ngram_size": 2, "engram.pad_id": 1,
              "engram.token_map": [0, 1, 2, 3], "engram.multipliers": [3, 7], "engram.primes": [7], "engram.offsets": [0]}
    if external_engram:
        native.update({"engram.layer_ids": [1, 2], "engram.multipliers": [3, 7, 5, 11],
                       "engram.primes": [7, 7], "engram.offsets": [0, 0]})
    kv.update({"deepseek41." + k: (9, (4, v)) if isinstance(v, list) else (4, v) for k, v in native.items()})
    embed = ("token_embd.weight", 30, [d, 4])
    engram_proj = [(f"blk.{layer}.{name}.weight", typ, shape) for layer in native["engram.layer_ids"]
                   for name, typ, shape in (("engram_kv", 30, [32, d]), ("engram_gate", 0, [d]))]
    if external_engram:
        folder = root / "Engram"   # the review directory may keep the model aliases next to the table aliases
        folder.mkdir()
        model = folder / "custom-IQ2_XXS-00001-of-00003.gguf"
        gguf(model, {**kv, "split.count": (4, 3), "split.no": (4, 0)}, [])
        gguf(folder / "custom-IQ2_XXS-00002-of-00003.gguf", {"split.count": (4, 3), "split.no": (4, 1)},
             [embed, *engram_proj])
        for layer in native["engram.layer_ids"]:
            gguf(folder / f"external-{layer}.gguf", {"split.count": (4, 10), "split.no": (4, layer + 6)},
                 [(f"blk.{layer}.engram_embd.weight", 20, [32, 8])])
    else:
        model = root / "custom-MXFP4.gguf"
        gguf(model, kv, [embed, ("blk.1.engram_embd.weight", 20, [32, 8]), *engram_proj])
    kv = {"general.architecture": (8, "dflash"), "dflash.dsv41_semantics": (7, checkpoint_taps),
          "tokenizer.ggml.mask_token_id": (4, 1), "dflash.block_size": (4, 5), "dflash.block_count": (4, 2),
          "dflash.target_layers": (9, (4, [0, 2] if checkpoint_taps else [1, 3])),
          "dflash.expert_count": (4, 2), "dflash.expert_used_count": (4, 1)}
    kv.update({"dflash." + k: (4, v) for k, v in common.items()})
    draft = root / "dspark-BF16.gguf"
    gguf(draft, kv, [("blk.0.attn_q_a.weight", 30, [d, 32]), ("blk.0.attn_output_a.weight", 30, [32, 32]),
                     ("blk.0.ffn_gate_exps.weight", 30, [d, 64, 2]), ("fc.weight", 30, [2 * d, d]),
                     ("enc.output_norm.weight", 0, [d]), ("output_norm.weight", 0, [d]),
                     ("conf_proj.weight", 0, [d + 32, 1]), ("markov_w1.weight", 30, [32, 4]),
                     ("markov_w2.weight", 30, [32, 4])])
    from vision_pack import mmproj_names, MMPROJ_MARKS
    kv = {"general.architecture": (8, "clip"), "clip.projector_type": (8, "deepseek41v"),
          "clip.vision.projection_dim": (4, d), "clip.vision.block_count": (4, 1),
          "clip.vision.embedding_length": (4, 32), "clip.vision.feed_forward_length": (4, 64),
          "clip.vision.patch_size": (4, 2)}
    ts = []
    for name, sources in mmproj_names(1).items():
        for source in sources:
            shape = [32, 32] if name.endswith("weight") and ("attn." in name or "mlp." in name) else [32]
            if name == "vision.patch_embed.proj.weight": shape = [2, 2, 3, 32]
            typ = 30 if name == "vision.patch_embed.proj.weight" else vision_type if len(shape) > 1 else 0
            ts.append((source, typ, shape))
    ts.extend((source, 0, [d]) for source in MMPROJ_MARKS.values())
    vision = root / "mmproj.gguf"
    gguf(vision, kv, ts)
    return model, draft, vision


class Local(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in ("say", "ok", "warn", "step"):
            p = patch.object(maya, name); p.start(); self.addCleanup(p.stop)

    def test_local_checkpoint_and_drafter_must_agree_before_linking(self):
        model, draft, vision = files(self.root / "download")
        other = draft.with_name("dspark-1017.gguf")
        draft.rename(other)
        chosen = {role: maya.review_candidate(path, role, [path]) for role, path in
                  (("model", model), ("drafter", other), ("vision", vision))}
        dest = self.root / "models"
        self.assertIsNone(maya.link_other_gguf(dest, chosen, "deepseek", checkpoint="1214"))
        self.assertFalse(dest.exists())
        linked = maya.link_other_gguf(dest, chosen, "deepseek", checkpoint="1017")
        self.assertEqual(linked["ds4_checkpoint"], "1017")

    def test_checkpoint_is_independent_of_local_quant(self):
        for v in ("1017", "1214"):
            inst = {"family": "deepseek", "ds4_quant": "local-gguf", "gguf": f"/models/DeepSeek-{v}-IQ2.gguf"}
            cfg = {"installer": inst}
            self.assertEqual(maya.Q.ds4_checkpoint(cfg), v)
            self.assertEqual(maya.Q.config_key(cfg), "local-gguf")
            inst.update(gguf="renamed.gguf", ds4_checkpoint=v)
            self.assertEqual(maya.Q.ds4_checkpoint(cfg), v)

    def test_missing_attention_sources_come_from_the_actual_matrices(self):
        g = SimpleNamespace(tensors=[(name, 30, [64, 64], 0) for name in
            ("blk.2.attn_compressor_kv.weight", "blk.8.attn_compressor_kv.weight",
             "blk.2.indexer.attn_q_b.weight", "blk.8.indexer.attn_q_b.weight", "blk.12.indexer.attn_q_b.weight")])
        kv = {"general.architecture": "deepseek41"}
        PG.newer_keys([g], kv)
        self.assertEqual(kv["deepseek41.attention.kv_source_layers"], [2, 8])
        self.assertEqual(kv["deepseek41.attention.indexer.source_layers"], [2, 8, 12])

        kv["deepseek41.attention.kv_source_layers"] = [2]
        PG.newer_keys([g], kv)
        self.assertEqual(kv["deepseek41.attention.kv_source_layers"], [2])

    def test_link_and_pack_with_external_engram_replacing_the_last_shard(self):
        source = self.root / "download"
        first, draft, vision = files(source, external_engram=True)
        with patch.object(maya, "choose", return_value=3):  # Link files
            linked = maya.review_downloaded_model(SimpleNamespace(), source, self.root / "models", "deepseek")
        second, absent = maya.shard_set(first)[1:]
        self.assertEqual([p.resolve() for p in linked["files"]], [first, second])
        self.assertEqual(linked["without"], [absent.name])
        self.assertEqual([p.resolve() for p in sorted(linked["engram"].glob("*.gguf"))],
                         [first.parent / "external-1.gguf", first.parent / "external-2.gguf"])
        self.assertFalse(absent.exists())
        with patch.multiple(maya, check_pc=lambda *_a, **_kw: {"gpus": []}, choose_context=lambda *_a: 4096,
                            tools_step=lambda *_a: None, build_step=lambda *_a: {}, mem_gb=lambda: (512, 400),
                            write_config_ds4=lambda *a, **_kw: a[3], ablate_step=lambda *_a: None,
                            drafting_choice=lambda *_a: "on", keep_drafting=lambda *_a: None):
            pack = maya.set_up_linked_gguf(SimpleNamespace(no_vision=False, repack=False), {}, linked, "deepseek")
        paths = maya.pack_index_files(pack)
        self.assertEqual({p.resolve() for p in paths}, {first, second, draft, vision,
                         first.parent / "external-1.gguf", first.parent / "external-2.gguf"})
        self.assertTrue(all(p.is_symlink() for p in paths))

    def test_missing_intermediate_shard_or_engram_table_is_not_a_valid_local_split(self):
        source = self.root / "download"
        first, _, _ = files(source, external_engram=True)
        second = maya.shard_set(first)[1]
        chosen = {"model": maya.review_candidate(first, "model", [first, second])}
        table = first.parent / "external-1.gguf"
        table.rename(table.with_suffix(".disabled"))
        self.assertIsNone(maya.link_other_gguf(self.root / "models", chosen, "deepseek"))
        table.with_suffix(".disabled").rename(table)
        second.unlink()
        self.assertIsNone(maya.link_other_gguf(self.root / "models", chosen, "deepseek"))
        self.assertFalse((self.root / "models").exists())

    def test_link_pack_and_change_selected_vision(self):
        model, draft, vision = files(self.root / "download")
        chosen = {role: maya.review_candidate(p, role, [p]) for role, p in
                  (("model", model), ("drafter", draft), ("vision", vision))}
        linked = maya.link_other_gguf(self.root / "models", chosen, "deepseek")
        self.assertTrue(linked)
        for role, source in (("model", model), ("drafter", draft), ("vision", vision)):
            self.assertTrue(linked[role].is_symlink())
            self.assertEqual(linked[role].resolve(), source)
        a = SimpleNamespace(no_vision=False, repack=False)
        pack = maya.ds4_pack_step(a, linked["folder"], gguf=True, files=linked["files"],
                                  local_only=True, linked_files=linked)
        kv = dict(line.split(" ", 1) for line in (pack / "ds4.txt").read_text().splitlines())
        self.assertEqual(kv["dspark_target_layer_ids"], "0,2")
        self.assertEqual(kv["compress_ratios"], "0,0,0,0,0")
        self.assertEqual(kv["dspark_block_size"], "5")
        entries = (pack / "tensors.txt").read_text()
        self.assertIn("mtp.0.attn.wo_a.slice.1.weight", entries)
        self.assertIn("mtp.0.ffn.experts.1.w1.weight", entries)
        self.assertIn("vision.blocks.0.mlp.w1.weight.part.1", entries)
        self.assertIn("image_start F32", entries)
        self.assertEqual(struct.unpack("<4s6i", (pack / "engram.bin").read_bytes()[:28]),
                         (b"DSE1", 4, 1, 2, 1, 32, 1))
        opts = SimpleNamespace(no_vision=False, env=[], port=None, host=None, api_key=None)
        with patch.object(maya, "ROOT", self.root), patch.object(maya, "saved_calibration", return_value=None), \
                patch.object(maya, "ds4_seed_profile", return_value=False), \
                patch.object(maya, "write_run_script", return_value=self.root / "run-test.sh"):
            path = maya.write_config_ds4(opts, {"gpus": [{"index": 0}, {"index": 1}]}, {}, pack, 262144,
                                         self.root / "models", linked["folder"], "local-gguf", linked_files=linked)
        cfg = json.loads(path.read_text())
        self.assertEqual(cfg["installer"]["local_drafter"], str(linked["drafter"]))
        self.assertEqual(cfg["installer"]["local_vision"], str(linked["vision"]))
        self.assertEqual(cfg["model_name"], "custom-mxfp4")
        self.assertNotEqual(maya.flag_value(cfg["args"], "--vision"), "off")
        self.assertEqual(maya.flag_value(cfg["args"], "--dspark"), "none")
        linked["vision"] = None
        maya.ds4_pack_step(a, linked["folder"], gguf=True, files=linked["files"], local_only=True, linked_files=linked)
        self.assertFalse(maya.ds4_pack_has_vision(pack))
        self.assertNotIn(vision.name, (pack / "tensors.txt").read_text())
        self.assertIn(draft.name, (pack / "tensors.txt").read_text())

    def test_standard_tap_indices_and_q8_vision(self):
        model, draft, vision = files(self.root / "download", 8, checkpoint_taps=False)
        import subprocess
        out = self.root / "pack"
        cmd = [sys.executable, str(ROOT / "tools/ds4/pack_gguf.py"), "--model", str(model.parent), "--out", str(out),
               "--shards", model.name, "--drafter", str(draft), "--vision", str(vision), "--no-companions"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("dspark_target_layer_ids 0,2", (out / "ds4.txt").read_text())
        self.assertIn("vision.blocks.0.attn.wqkv.weight Q8_0", (out / "tensors.txt").read_text())


if __name__ == "__main__":
    unittest.main()
