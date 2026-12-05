"""Ergo setup cache defaults and reconfiguration without a model or GPU."""
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import maya
from ergo import setup_local


class ErgoSetup(unittest.TestCase):
    def configure(self, old_args=None):
        with tempfile.TemporaryDirectory() as work, ExitStack() as stack:
            root = Path(work)
            folder = root / "Ergo-local-IQ2_S"
            model = folder / "Ergo-IQ2_S-00001-of-00009.gguf"
            exe = root / "maya-ergo"
            exe.touch()
            a = SimpleNamespace(yes=old_args is not None, model_dir=None, port=None, env=[], host=None, api_key=None)
            prev = {} if old_args is None else {"args": old_args, "installer": {"model_dir": str(folder), "local_model": model.name}}
            stubs = dict(ROOT=root, setup_models_dir=root, check_pc={"gpus": [{"index": 0}]},
                         choose_context=8192, tools_step=None, build_step={}, exe_for_target=exe,
                         choose_with_add={"folder": folder, "model": model}, write_run_script=root / "run-ergo.sh",
                         step=None, ok=None)
            for name, result in stubs.items():
                if name == "ROOT":
                    stack.enter_context(patch.object(maya, name, result))
                else:
                    stack.enter_context(patch.object(maya, name, return_value=result))
            stack.enter_context(patch.object(setup_local, "write"))
            plan = stack.enter_context(patch.object(setup_local.subprocess, "run",
                                                     return_value=SimpleNamespace(returncode=0, stdout="")))
            cfg = json.loads(setup_local.setup(maya, a, prev).read_text())
            plan.assert_called_once()
            self.assertEqual(plan.call_args.args[0], [str(exe), *cfg["args"], "--plan"])
            self.assertEqual(cfg["args"].count("--expert-cache-slots"), 1)
            self.assertEqual(cfg["args"].count("--prefill-batch"), 1)
            self.assertNotIn("--dspark", cfg["args"])
            return cfg["args"]

    def test_setup_fills_in_defaults_for_new_and_legacy_profiles(self):
        for old_args in (None, []):
            with self.subTest(old_args=old_args):
                args = self.configure(old_args)
                self.assertEqual(maya.flag_value(args, "--expert-cache-slots"), "64")
                self.assertEqual(maya.flag_value(args, "--prefill-batch"), "32")
                self.assertNotIn("--prefill-expert-cache-slots", args)

    def test_reconfiguration_preserves_explicit_prefill_batch(self):
        for value in ("1", "8", "16"):
            with self.subTest(value=value):
                args = self.configure(["--prefill-batch", value])
                self.assertEqual(maya.flag_value(args, "--expert-cache-slots"), "64")
                self.assertEqual(maya.flag_value(args, "--prefill-batch"), value)

    def test_reconfiguration_preserves_explicit_prefill_attention(self):
        args = self.configure(["--prefill-attention", "batched"])
        self.assertEqual(maya.flag_value(args, "--prefill-attention"), "batched")

    def test_reconfiguration_preserves_explicit_prefill_pipeline(self):
        args = self.configure(["--prefill-pipeline", "2"])
        self.assertEqual(maya.flag_value(args, "--prefill-pipeline"), "2")

    def test_reconfiguration_preserves_explicit_cache_size(self):
        for value in ("0", "32", "128"):
            with self.subTest(value=value):
                args = self.configure(["--expert-cache-slots", value])
                self.assertEqual(maya.flag_value(args, "--expert-cache-slots"), value)

    def test_reconfiguration_preserves_explicit_prefill_cache(self):
        args = self.configure(["--prefill-expert-cache-slots", "32"])
        self.assertEqual(maya.flag_value(args, "--prefill-expert-cache-slots"), "32")
        self.assertEqual(maya.flag_value(args, "--expert-cache-slots"), "64")


if __name__ == "__main__":
    unittest.main()
