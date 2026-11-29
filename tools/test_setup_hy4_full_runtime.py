"""Full Hy4 executable routing and compatibility, without GPU or model weights."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import maya
from serve import models
from test_setup_hy4 import args


class FullRuntime(unittest.TestCase):
    def test_binaries_are_separate_build_and_process_targets(self):
        self.assertEqual(maya.exe_for_target("maya-hy4-full"), maya.HY4_FULL_EXE)
        self.assertNotEqual(maya.HY4_FULL_EXE, maya.HY4_EXE)
        self.assertIn("maya-hy4-full", maya.ENGINE_TARGETS)
        self.assertIn("maya-hy4-full", maya.ENGINE_PROCESSES)

    def test_old_full_profile_migrates_without_changing_model_state(self):
        cfg = {"exe": "/old/build/maya-hy4", "args": ["--pack", "/models/full/maya-hy4", "--dfly2"],
               "env": {"HY4_HOT_FILE": "/models/full/maya-hy4/expert-hot.bin"},
               "installer": {"family": "hy4", "hy4_arch": "hy_v4"}, "thinking_budget": 65536}
        before = json.loads(json.dumps(cfg))
        self.assertTrue(maya.fix_config_names(cfg))
        self.assertEqual(cfg.pop("exe"), str(maya.HY4_FULL_EXE))
        before.pop("exe")
        self.assertEqual(cfg, before)

    def test_legacy_pack_identifies_full_model_without_installer_marker(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "maya-hy4"
            p.mkdir()
            cfg = {"exe": "/old/build/maya-hy4", "cwd": t, "args": ["--pack", "maya-hy4"]}
            (p / "hy4.txt").write_text("arch hy_v4\n")
            self.assertTrue(models.hy4_full(cfg))
            self.assertEqual(maya.setup_family(cfg), "hy4_full")
            self.assertEqual(maya.bench_exe(cfg), maya.HY4_FULL_EXE)
            (p / "hy4.txt").write_text("arch hy_v4_flash\n")
            self.assertFalse(models.hy4_full(cfg))
            self.assertEqual(maya.bench_exe(cfg), maya.HY4_EXE)
            self.assertFalse(maya.fix_config_names(cfg))

    def test_setup_writes_full_executable_and_keeps_pack_and_profile(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            pack = root / "Hy4-IQ3_S" / "maya-hy4"
            pack.mkdir(parents=True)
            (pack / "hy4.txt").write_text("arch hy_v4\n")
            with patch.object(maya, "ROOT", root), patch.object(maya, "write_run_script"), \
                    patch.object(maya, "step"), patch.object(maya, "ok"):
                path = maya.write_config_hy4(args(), {"gpus": [{"index": 0}]}, {}, pack, 128000,
                                             root, pack.parent, quant="local",
                                             extra={"hy4_arch": "hy_v4"})
            cfg = json.loads(path.read_text())
            self.assertEqual(cfg["exe"], str(maya.HY4_FULL_EXE))
            self.assertEqual(maya.flag_value(cfg["args"], "--pack"), str(pack))
            self.assertEqual(cfg["env"]["HY4_PREFILL_PIPELINE"], "1")
            self.assertEqual(cfg["env"]["HY4_ROUTE"], "stream")


if __name__ == "__main__":
    unittest.main()
