"""Explicit Hy4 DFly2 selection, setup reuse and migration; no GPU or downloads."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import maya
from serve import models
from test_setup_hy4 import args, hy4_cfg


class ExternalDrafter(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.pack = self.root / "model" / "maya-hy4"
        self.pack.mkdir(parents=True)
        (self.pack / "hy4.txt").write_text(f"arch hy_v4\ndfly_layers 1\nmodel_dir {self.pack.parent}\n")
        (self.pack / "tensors.txt").write_text("file 0 trunk.gguf\nfile 1 old head.gguf\n"
                "t token_embd.weight BF16 0 0 512 256\nt model.dfly_layers.0.test F32 1 0 4 1\n")
        self.cfg = {"exe": str(maya.HY4_FULL_EXE), "cwd": str(self.root),
                    "args": ["--pack", str(self.pack), "--dfly2", "--draft", "3"],
                    "env": {"HY4_HOT_LEARN": "1"}, "sampling": {"temperature": 1}, "thinking_budget": 65536}

    def test_explicit_file_overrides_legacy_and_ui_keeps_it(self):
        cfg = hy4_cfg(self.root / "ui", mtp=False)
        cfg["args"] += ["--drafter", str(self.root / "custom Q5_K.gguf")]
        self.assertTrue(models.hy4_has_dfly2(cfg))
        self.assertIn("dfly2", models.choices(cfg)["draft"])
        for mode in ("dfly2", "none", "auto"):
            cfg = models.apply(cfg, {"draft": mode})
            self.assertEqual(models.hy4_drafter_path(cfg), self.root / "custom Q5_K.gguf")
        self.cfg["args"] += ["--drafter", "custom Q8_0.gguf"]
        self.assertEqual(models.hy4_drafter_path(self.cfg), self.root / "custom Q8_0.gguf")

    def test_migration_is_idempotent_and_preserves_every_other_setting(self):
        expected = copy.deepcopy(self.cfg)
        expected["args"] += ["--drafter", str(self.pack.parent / "old head.gguf")]
        self.assertTrue(maya.fix_config_names(self.cfg))
        self.assertEqual(self.cfg, expected)
        self.assertFalse(maya.fix_config_names(self.cfg))
        self.cfg["exe"] = "/external/build/maya-hy4-full"
        self.cfg["args"] = self.cfg["args"][:-2]
        self.assertFalse(maya.fix_config_names(self.cfg))

    def test_repeated_setup_keeps_custom_drafter_even_when_drafting_is_off(self):
        self.cfg["args"] += ["--drafter", str(self.root / "my Q8.gguf")]
        with patch.object(maya, "ROOT", self.root), patch.object(maya, "write_run_script"), \
                patch.object(maya, "step"), patch.object(maya, "ok"):
            filename = self.root / "maya-model.json"
            filename.write_text(json.dumps(self.cfg))
            path = maya.write_config_hy4(args(), {"gpus": [{"index": 0}]}, {}, self.pack,
                                        128000, self.root, self.pack.parent, quant="local",
                                        extra={"hy4_arch": "hy_v4"})
            result = json.loads(path.read_text())
        self.assertEqual(models.hy4_drafter_path(result), self.root / "my Q8.gguf")
        self.assertNotIn("--dfly2", result["args"])

    def test_new_and_legacy_pack_reused_when_drafter_changes_or_disappears(self):
        trunk = self.pack.parent / "trunk.gguf"
        trunk.touch()
        for f in ("tokenizer/vocab.json", "tokenizer/chat_template.jinja"):
            p = self.pack / f; p.parent.mkdir(exist_ok=True); p.touch()
        (self.pack / maya.PACK_SOURCES).write_text(json.dumps({"tools": "unchanged"}))
        a = SimpleNamespace(repack=False)
        with patch.object(maya.S, "source_hash", return_value="unchanged"), \
                patch.object(maya, "gguf_head", return_value=(maya.HY4_FULL_ARCH, {})), \
                patch.object(maya, "pack_stale", return_value=None), \
                patch.object(maya, "run", side_effect=AssertionError("trunk repacked")), \
                patch.object(maya, "ok"):
            for head in (self.root / "different Q5.gguf", None):
                self.assertEqual(maya.hy4_pack_step(a, self.pack.parent, [trunk], dfly=head, local=True), self.pack)
            (self.pack / "tensors.txt").write_text("file 0 trunk.gguf\nt token_embd.weight BF16 0 0 512 256\n")
            self.assertEqual(maya.hy4_pack_step(a, self.pack.parent, [trunk], dfly=self.root/"head.gguf", local=True), self.pack)


if __name__ == "__main__":
    unittest.main()
