"""NemoChonk Flash GGUF and setup tests, no network or GPU."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import maya
import nemochonk_extract_tokenizer as tokenizer
from serve.frontend import ChatTemplate, effort_kwargs
from serve import models
from test_setup_glm_local import gguf


def make(path, width=5632, layers=52, mtp=False):
    return gguf(path, "nemochonk", metadata={"nemochonk.embedding_length": width,
                "nemochonk.block_count": layers + int(mtp), "nemochonk.nextn_predict_layers": int(mtp)},
                tensors=[(f"blk.{layers}.nextn.eh_proj.weight" if mtp else "blk.0.attn_norm.weight", (1,))])


class Flash(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.src = self.root / "source"
        self.model = make(self.src / "renamed.gguf")
        self.head = make(self.src / "another.gguf", mtp=True)
        self.proj = gguf(self.src / "vision.gguf", "clip", metadata={
            "clip.projector_type": "pixtral", "clip.vision.projection_dim": 5632})
        self.tpl = self.src / "chat_template.jinja"
        self.tpl.write_text("[MODEL_SETTINGS][INST]")
        self.a = SimpleNamespace(yes=True, model_dir=str(self.src), models_dir=str(self.root / "models"),
                                 model=None, gguf_dir=None, draft=None, no_vision=False)

    def test_detect(self):
        self.assertEqual(maya.choose_family(self.a, {}), maya.NC_FLASH)
        for f in (self.model, self.head, self.proj):
            with self.assertRaises(ValueError):
                maya.nemochonk_local_info(f)
        for f in (make(self.root / "nano.gguf", 3072, 36), make(self.root / "bad.gguf", 5632, 51, True),
                  gguf(self.root / "clip.gguf", "clip", metadata={
                      "clip.projector_type": "pixtral", "clip.vision.projection_dim": 3072})):
            with self.assertRaises(ValueError):
                maya.nemochonk_local_info(f, flash=True)

    def test_missing_part(self):
        f = make(self.root / "missing-00001-of-00002.gguf")
        with self.assertRaises(ValueError):
            maya.nemochonk_local_info(f, flash=True)

    def test_interactive_link_and_reconfigure(self):
        self.a.yes = False
        self.a.model_dir = None
        with patch.object(maya, "ask", side_effect=["0", "4"]), \
             patch.object(maya.S, "ask_text", return_value=str(self.src)), \
             patch.object(maya, "sha256_checked", side_effect=AssertionError):
            chosen = maya.choose_nemochonk_flash(self.a, {})
        home = chosen["folder"]
        for linked, original in ((chosen["model"], self.model), (chosen["drafter"], self.head),
                                 (chosen["vision"], self.proj), (home / self.tpl.name, self.tpl)):
            self.assertTrue(linked.is_symlink())
            self.assertEqual(linked.resolve(), original)
        self.a.yes = self.a.no_vision = True
        self.a.model_dir = str(self.src)
        self.a.drafting = "off"
        bare = maya.choose_nemochonk_flash(self.a, {})
        self.assertNotIn("drafter", bare)
        self.assertNotIn("vision", bare)
        with patch.object(maya, "ROOT", self.root), patch.object(maya, "BUILD", self.root / "build"):
            self.a.parallel, self.a.batch_decode = 6, 3
            for item in (chosen, bare):
                path = maya.write_config_nemochonk(self.a, {"backend": "cuda", "gpus": [{"index": 0}]}, {},
                        item["model"], home / "tokenizer", 131072, "f16", "auto" if item is chosen else "off",
                        home.parent, home, item.get("vision"), {}, key=None, linked=item)
                cfg = maya.read_json(path)
                self.assertEqual(Path(cfg["exe"]).stem, maya.NC_FLASH_TARGET)
                self.assertEqual(maya.setup_family(cfg), maya.NC_FLASH)
                self.assertTrue(maya.parallel_ok(self.a, maya.NC_FLASH, cfg))
                self.assertEqual(models.flag(cfg["args"], "--parallel"), "6")
                self.assertEqual(models.flag(cfg["args"], "--batch-decode"), "3")
                self.a.parallel = self.a.batch_decode = None  # keep both on reconfiguration
                self.assertEqual("--mtp" in cfg["args"], item is chosen)
                self.assertIn("Flash", maya.Q.config_label(cfg))
                if item is bare:
                    self.assertFalse(models.nemochonk_has_mtp(cfg))

    def test_flash_template_priority(self):
        link = self.root / "linked.gguf"
        link.symlink_to(self.model)
        md = {"tokenizer.chat_template": "[MODEL_SETTINGS][INST]embedded"}
        self.assertEqual(tokenizer._flash_template(link, md), self.tpl.read_text())
        self.tpl.write_text("invalid")
        with self.assertRaisesRegex(ValueError, "compatible"):
            tokenizer._flash_template(link, md)
        self.tpl.unlink()
        self.assertEqual(tokenizer._flash_template(link, md), md["tokenizer.chat_template"])

    def test_flash_without_template(self):
        self.tpl.unlink()
        tokens = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]",
                  "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[TOOL_CALLS]", "[IMG]"] + [""] * 6
        tokens += ["[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]"] + [""] * 13
        tokens += ["[ARGS]", "[CALL_ID]", "[THINK]", "[/THINK]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]"]
        out = self.root / "tokenizer"
        with patch.object(tokenizer, "GGUFFile") as reader:
            reader.return_value.metadata = {"tokenizer.ggml.tokens": tokens, "tokenizer.ggml.merges": []}
            tokenizer.extract(self.model, out, flash=True)
            tpl = ChatTemplate(out / "chat_template.jinja")
            prompt = tpl.render([{"role": "user", "content": "hello"}], **effort_kwargs("high"))
            self.assertIn("[MODEL_SETTINGS]", prompt)
            self.assertTrue(prompt.endswith("[INST]hello[/INST]"))
            tokens[36] = "unknown"
            with self.assertRaisesRegex(ValueError, "control tokens"):
                tokenizer.extract(self.model, self.root / "bad", flash=True)
            self.assertFalse((self.root / "bad" / "vocab.json").exists())

    def test_kv(self):
        for layers in (12, 13):
            self.assertEqual(maya.nemochonk_kv_bytes(131072, "f16", layers), 131072 * 640 * 2 * layers)


if __name__ == "__main__":
    unittest.main()
