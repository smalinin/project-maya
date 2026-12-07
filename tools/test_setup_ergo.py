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
    def configure(self, old_args=None, *, gpus=6, head_dim=128, drafting=None, assets=None,
                  compact=False, file_type=None, old_env=None, env=(), return_profile=False,
                  calibration=None, context=None, menu_index=0):
        with tempfile.TemporaryDirectory() as work, ExitStack() as stack:
            root = Path(work)
            folder = root / "Ergo-local-IQ2_S"
            model = folder / "Ergo-IQ2_S-00001-of-00009.gguf"
            drafter = folder / "Ergo-dspark-Q8_0.gguf"
            exe = root / "maya-ergo"
            exe.touch()
            a = SimpleNamespace(yes=old_args is not None, model_dir=None, port=None, env=list(env), host=None, api_key=None,
                                drafting=drafting, context=context)
            old_tokenizer = root / "exported-spm"
            prev = {} if old_args is None else {"args": old_args, "tokenizer": str(old_tokenizer),
                                               "installer": {"model_dir": str(folder), "local_model": model.name}}
            if prev and old_env:
                prev["env"] = old_env
            if prev and drafting == "on":
                folder.mkdir()
                drafter.touch()
                prev["installer"]["dspark_file"] = drafter.name
            stubs = dict(ROOT=root, setup_models_dir=root, check_pc={"gpus": [{"index": i} for i in range(gpus)]},
                         choose=menu_index, tools_step=None, build_step={}, exe_for_target=exe,
                         choose_with_add={"folder": folder, "model": model, "drafter": drafter if drafting else None},
                         write_run_script=root / "run-ergo.sh",
                         step=None, ok=None)
            for name, result in stubs.items():
                if name == "ROOT":
                    stack.enter_context(patch.object(maya, name, result))
                else:
                    stack.enter_context(patch.object(maya, name, return_value=result))
            write = stack.enter_context(patch.object(setup_local, "write"))
            check_export = stack.enter_context(patch.object(setup_local, "check_export"))
            metadata = {"ergo.attention.key_length": head_dim}
            if file_type is not None:
                metadata["general.file_type"] = file_type
            if compact:
                metadata["ergo.expert_count"] = [0,8,12]
            if assets:
                # The linked installation only has the GGUF symlink. Setup
                # must find the sidecars beside its target or ask for them.
                folder.mkdir()
                source = root / "source"
                source.mkdir()
                original = source / model.name
                original.touch()
                model.symlink_to(original)
                storage = source if assets == "colocated" else root / "other"
                exported = storage / "tokenizer"
                exported.mkdir(parents=True)
                spm = exported / "ergo_spm.json"
                spm.touch()
                basis = storage / "ergo.rht256"
                basis.write_text("MAYA-ERGO-RHT256 1 101\n")
                metadata.update({"magnitude.input_basis.kind": "rht256", "magnitude.input_basis.seed": 101,
                                 "tokenizer.ggml.model": "ergo"})
                if assets == "browse":
                    prompt = stack.enter_context(patch.object(maya.S, "ask_text", side_effect=[str(basis), str(spm)]))
                else:
                    prompt = stack.enter_context(patch.object(maya.S, "ask_text", side_effect=AssertionError))
            if calibration:
                location = {"linked": folder, "source": model.resolve().parent}
                if assets:
                    location["basis"] = basis.parent
                trace = location[calibration] / "ergo-tg-split-calibration.tg"
                trace.parent.mkdir(exist_ok=True)
                trace.touch()
            stack.enter_context(patch.object(setup_local, "GGUFFile",
                                             return_value=SimpleNamespace(metadata=metadata)))
            plan = stack.enter_context(patch.object(setup_local.subprocess, "run",
                                                     return_value=SimpleNamespace(returncode=0, stdout="")))
            cfg = json.loads(setup_local.setup(maya, a, prev).read_text())
            plan.assert_called_once()
            preflight = list(cfg["args"])
            if "--tg-split-profile" in preflight:
                at = preflight.index("--tg-split-profile")
                del preflight[at:at+2]
            self.assertEqual(plan.call_args.args[0], [str(exe), *preflight, "--plan"])
            for key, value in cfg["env"].items():
                self.assertEqual(plan.call_args.kwargs["env"][key], value)
            self.assertEqual(cfg["args"].count("--expert-cache-slots"), 1)
            self.assertEqual(cfg["args"].count("--prefill-batch"), 1)
            self.assertEqual("--dspark" in cfg["args"], drafting == "on")
            if old_args and "--rht-basis" in old_args:
                self.assertEqual(cfg["tokenizer"], str(old_tokenizer))
                check_export.assert_called_once_with(model, old_tokenizer)
                write.assert_not_called()
            if assets:
                self.assertEqual(cfg["tokenizer"], str(exported))
                self.assertEqual(maya.flag_value(cfg["args"], "--rht-basis"), str(basis))
                check_export.assert_called_once_with(model, exported)
                write.assert_not_called()
                self.assertEqual(prompt.call_count, 2 if assets == "browse" else 0)
            return cfg if return_profile else cfg["args"]

    def test_setup_context_menu_for_compact_and_iq2_xxs(self):
        for compact in (True, False):
            for index, context in enumerate((131072, 262144, 524288), start=4):
                with self.subTest(compact=compact, context=context):
                    args = self.configure(compact=compact, file_type=19, menu_index=index)
                    self.assertEqual(maya.flag_value(args, "--max-context"), str(context))

    def test_noninteractive_setup_preserves_125k_unless_overridden(self):
        old = ["--max-context", "128000"]
        args = self.configure(old, file_type=19)
        self.assertEqual(maya.flag_value(args, "--max-context"), "128000")
        args = self.configure(old, file_type=19, context=524288)
        self.assertEqual(maya.flag_value(args, "--max-context"), "524288")

    def test_setup_fills_in_defaults_for_new_and_legacy_profiles(self):
        for old_args in (None, []):
            with self.subTest(old_args=old_args):
                args = self.configure(old_args)
                self.assertEqual(maya.flag_value(args, "--expert-cache-slots"), "96")
                self.assertEqual(maya.flag_value(args, "--prefill-batch"), "32")
                self.assertNotIn("--prefill-expert-cache-slots", args)
                self.assertNotIn("--reserve-mib", args)
                self.assertNotIn("--layer-split", args)
                self.assertNotIn("--expert-residency", args)
                for flag, expected in (("--prefill-attention", "batched"), ("--prefill-pipeline", "2"),
                                       ("--prefill-experts", "grouped")):
                    self.assertEqual(args.count(flag), 1)
                    self.assertEqual(maya.flag_value(args, flag), expected)

    def test_reconfiguration_preserves_explicit_prefill_batch(self):
        for compact in (False, True):
            for value in ("1", "8", "16", "32", "256", "512"):
                with self.subTest(compact=compact, value=value):
                    args = self.configure(["--prefill-batch", value], compact=compact, file_type=19)
                    self.assertEqual(maya.flag_value(args, "--expert-cache-slots"), "96")
                    self.assertEqual(maya.flag_value(args, "--prefill-batch"), value)

    def test_reconfiguration_preserves_explicit_reference_modes(self):
        old = ["--prefill-attention", "reference", "--prefill-pipeline", "1", "--prefill-experts", "reference"]
        for compact in (False, True):
            with self.subTest(compact=compact):
                args = self.configure(old, compact=compact)
                for flag, expected in zip(old[::2],old[1::2]):
                    self.assertEqual(args.count(flag), 1)
                    self.assertEqual(maya.flag_value(args, flag), expected)

    def test_batch_one_does_not_get_batched_modes(self):
        args = self.configure(["--prefill-batch", "1"])
        for flag in ("--prefill-attention", "--prefill-pipeline", "--prefill-experts"):
            self.assertNotIn(flag, args)

    def test_fused_decode_default_and_explicit_overrides(self):
        key = "MAYA_ERGO_TG_KV_SPLIT_MIN"
        self.assertEqual(self.configure(return_profile=True)["env"][key], "8192")
        self.assertNotIn(key, self.configure(head_dim=64, return_profile=True)["env"])
        self.assertEqual(self.configure([], old_env={key:"0"}, return_profile=True)["env"][key], "0")
        self.assertEqual(self.configure([], old_env={key:"0"}, env=(f"{key}=16384",),
                                        return_profile=True)["env"][key], "16384")

    def test_iq2_xxs_decode_defaults_and_reconfiguration(self):
        router, graphs, helper = "MAYA_ERGO_GPU_ROUTER", "MAYA_ERGO_TG_GRAPHS", "MAYA_ERGO_TG_SHARED_FFN"
        for old_args in (None, []):
            with self.subTest(old_args=old_args):
                env = self.configure(old_args, file_type=19, old_env={helper: "1:31,32,33"},
                                     return_profile=True)["env"]
                self.assertEqual((env[router], env[graphs]), ("1", "1"))
                self.assertNotIn(helper, env)
        env = self.configure([], file_type=19, old_env={router: "0", graphs: "0", "CUSTOM": "kept"},
                             env=(f"{graphs}=1", f"{helper}=0:1"), return_profile=True)["env"]
        self.assertEqual((env[router], env[graphs], env[helper], env["CUSTOM"]), ("0", "1", "0:1", "kept"))

    def test_iq2_xxs_defaults_are_specific_to_the_full_model(self):
        for compact, file_type in ((True, None), (True, 19), (False, 28)):
            with self.subTest(compact=compact, file_type=file_type):
                cfg = self.configure(compact=compact, file_type=file_type, return_profile=True)
                self.assertEqual(maya.flag_value(cfg["args"], "--prefill-batch"), "256" if compact else "32")
                env = cfg["env"]
                self.assertNotIn("MAYA_ERGO_GPU_ROUTER", env)
                self.assertNotIn("MAYA_ERGO_TG_GRAPHS", env)
                saved = {"MAYA_ERGO_TG_SHARED_FFN": "0:12"}
                env = self.configure([], compact=compact, file_type=file_type,
                                     old_env=saved, return_profile=True)["env"]
                self.assertEqual(env["MAYA_ERGO_TG_SHARED_FFN"], "0:12")

    def test_compact_prefill_defaults_and_expert_learning(self):
        for old_args in (None, []):
            with self.subTest(old_args=old_args):
                cfg = self.configure(old_args, compact=True, return_profile=True)
                args = cfg["args"]
                for flag, value in (("--prefill-batch", "256"), ("--prefill-attention", "batched"),
                                    ("--prefill-pipeline", "8"), ("--reserve-mib", "2048"),
                                    ("--layer-split", "auto"), ("--expert-residency", "profile")):
                    self.assertEqual(args.count(flag), 1)
                    self.assertEqual(maya.flag_value(args, flag), value)
                self.assertEqual(Path(maya.flag_value(args, "--expert-profile-save")).name, "ergo-expert-hot.txt")
                self.assertEqual(maya.flag_value(args, "--expert-cache-slots"), "96")
                self.assertEqual(cfg["env"]["MAYA_ERGO_TG_KV_SPLIT_MIN"], "8192")

    def test_compact_reconfiguration_preserves_explicit_placement(self):
        old = ["--reserve-mib", "0", "--layer-split", "1,2", "--expert-residency", "balanced"]
        args = self.configure(old, compact=True)
        for flag, value in zip(old[::2], old[1::2]):
            self.assertEqual(args.count(flag), 1)
            self.assertEqual(maya.flag_value(args, flag), value)

    def test_attention_default_requires_supported_head_width(self):
        args = self.configure(head_dim=64)
        self.assertNotIn("--prefill-attention", args)
        self.assertEqual(maya.flag_value(args, "--prefill-pipeline"), "2")
        self.assertEqual(maya.flag_value(args, "--prefill-experts"), "grouped")

    def test_pipeline_default_requires_compatible_setup(self):
        args = self.configure(gpus=1)
        self.assertNotIn("--prefill-pipeline", args)
        self.assertEqual(maya.flag_value(args, "--prefill-experts"), "grouped")
        args = self.configure(compact=True, drafting="on")
        self.assertEqual(maya.flag_value(args, "--prefill-pipeline"), "8")

    def test_learning_profile_allows_pipeline(self):
        args = self.configure(["--expert-profile-save", "learn.profile"])
        self.assertEqual(maya.flag_value(args, "--prefill-pipeline"), "2")
        self.assertEqual(maya.flag_value(args, "--expert-profile-save"), "learn.profile")

    def test_magnitude_reconfiguration_enables_learning_and_both_grouped_paths(self):
        args = self.configure(["--rht-basis", "basis.txt"])
        self.assertEqual(maya.flag_value(args, "--rht-basis"), "basis.txt")
        self.assertEqual(maya.flag_value(args, "--prefill-mxfp8"), "grouped")
        self.assertEqual(maya.flag_value(args, "--prefill-experts"), "grouped")
        self.assertEqual(maya.flag_value(args, "--prefill-pipeline"), "2")
        self.assertEqual(Path(maya.flag_value(args, "--expert-profile-save")).name, "ergo-expert-hot.txt")

    def test_new_magnitude_setup_has_the_same_prefill_defaults(self):
        for assets in ("colocated", "browse"):
            with self.subTest(assets=assets):
                args = self.configure(assets=assets, file_type=19)
                for flag, value in (("--prefill-batch", "512"), ("--prefill-attention", "batched"),
                                    ("--prefill-experts", "grouped"), ("--prefill-mxfp8", "grouped"),
                                    ("--prefill-pipeline", "8"), ("--expert-cache-slots", "96"),
                                    ("--reserve-mib", "2048"), ("--layer-split", "auto"),
                                    ("--expert-residency", "profile")):
                    self.assertEqual(maya.flag_value(args, flag), value)
                self.assertEqual(Path(maya.flag_value(args, "--expert-profile-save")).name, "ergo-expert-hot.txt")

    def test_magnitude_reconfiguration_preserves_explicit_options(self):
        args = self.configure(["--rht-basis", "basis.txt", "--expert-profile", "frozen.profile",
                               "--prefill-mxfp8", "reference"])
        self.assertEqual(maya.flag_value(args, "--expert-profile"), "frozen.profile")
        self.assertNotIn("--expert-profile-save", args)
        self.assertEqual(maya.flag_value(args, "--prefill-mxfp8"), "reference")

    def test_frozen_profile_allows_pipeline(self):
        args = self.configure(["--expert-profile", "frozen.profile"])
        self.assertEqual(maya.flag_value(args, "--prefill-pipeline"), "2")

    def test_explicit_expert_residency_is_preserved(self):
        args = self.configure(["--expert-profile", "frozen.profile", "--expert-residency", "profile"])
        self.assertEqual(maya.flag_value(args, "--expert-residency"), "profile")

    def test_tg_split_calibration_is_preserved(self):
        for drafting in (None, "on"):
            with self.subTest(drafting=drafting):
                args = self.configure(["--layer-split", "auto", "--tg-split-profile", "calibration.tg"],
                                      drafting=drafting)
                self.assertEqual(maya.flag_value(args, "--tg-split-profile"), "calibration.tg")

    def test_setup_finds_iq2_xxs_split_calibration(self):
        for location in ("linked", "source", "basis"):
            with self.subTest(location=location):
                args = self.configure(file_type=19, assets="browse", calibration=location)
                trace = Path(maya.flag_value(args, "--tg-split-profile"))
                expected_parent = {"linked": "Ergo-local-IQ2_S", "source": "source", "basis": "other"}[location]
                self.assertEqual(trace.parent.name, expected_parent)
                self.assertEqual(trace.name, "ergo-tg-split-calibration.tg")
        for options in ({"file_type": 22}, {"gpus": 1}, {"old_args": ["--layer-split", "1,2"]},
                        {"drafting": "on"}):
            with self.subTest(**options):
                args = self.configure(**({"file_type": 19, "calibration": "linked"} | options))
                self.assertNotIn("--tg-split-profile", args)

    def test_iq2_xxs_starts_expert_learning_without_rht_basis(self):
        args = self.configure(file_type=19)
        self.assertEqual(maya.flag_value(args, "--expert-residency"), "profile")
        self.assertEqual(Path(maya.flag_value(args, "--expert-profile-save")).name, "ergo-expert-hot.txt")
        self.assertNotIn("--tg-split-profile", args)

    def test_reconfiguration_preserves_explicit_cache_size(self):
        for value in ("0", "32", "128"):
            with self.subTest(value=value):
                args = self.configure(["--expert-cache-slots", value])
                self.assertEqual(maya.flag_value(args, "--expert-cache-slots"), value)

    def test_reconfiguration_preserves_explicit_prefill_cache(self):
        args = self.configure(["--prefill-expert-cache-slots", "32"])
        self.assertEqual(maya.flag_value(args, "--prefill-expert-cache-slots"), "32")
        self.assertEqual(maya.flag_value(args, "--expert-cache-slots"), "96")


if __name__ == "__main__":
    unittest.main()
