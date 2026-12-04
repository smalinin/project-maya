"""Tests for Step-5 selection and config settings without model weights or GPU."""
from pathlib import Path
from types import SimpleNamespace
import json
import sys
import tempfile
import unittest
from unittest.mock import patch
from contextlib import ExitStack

sys.path.insert(0,str(Path(__file__).resolve().parent))
import maya
from serve import models, server
from step5 import setup_local


def template(args,installer=None):
    return {"exe":"/some/build/maya-step5","args":args,"gpu":[2,1,0],
            "installer":{"family":"step5","embedded_mtp":True,
                         "local_drafter":"/models/external MTP.gguf",**(installer or {})}}


class Step5(unittest.TestCase):
    def test_explicit_and_embedded_drafters_can_be_switched(self):
        old=template(["--pack","/models/step5","--drafting","off"])
        self.assertEqual(models.family(old),"step5")
        self.assertEqual(models.choices(old)["draft"],["mtp","external","none"])
        ext=models.apply(old,{"draft":"external","kv":"q8","prefill_chunk":256})
        self.assertEqual(models.settings_of(ext)["draft"],"external")
        self.assertEqual(models.flag(ext["args"],"--drafter"),"/models/external MTP.gguf")
        self.assertEqual(models.flag(ext["args"],"--kv"),"q8")
        self.assertEqual(models.flag(ext["args"],"--chunk"),"256")
        embedded=models.apply(ext,{"draft":"mtp"})
        self.assertEqual(models.settings_of(embedded)["draft"],"mtp")
        self.assertNotIn("--drafter",embedded["args"])
        off=models.apply(embedded,{"draft":"none"})
        self.assertEqual(models.settings_of(off)["draft"],"none")
        self.assertEqual(models.apply(off,{"draft":"external"})["installer"]["draft_source"],"external")

    def test_global_and_sliding_kv_overrides_are_independent(self):
        cfg=template(["--pack","/models/step5","--kv","q8"])
        self.assertEqual(models.settings_of(cfg)["kv_swa"],"default")
        self.assertEqual(models.settings_of(cfg)["kv_csa"],"default")
        mixed=models.apply(cfg,{"kv_swa":"f16"})
        self.assertEqual(models.flag(mixed["args"],"--kv"),"q8")
        self.assertEqual(models.flag(mixed["args"],"--kv-swa"),"f16")
        explicit=models.apply(mixed,{"kv_csa":"q8"})
        self.assertEqual(models.settings_of(explicit)["kv_csa"],"q8")
        self.assertEqual(models.settings_of(explicit)["kv_swa"],"f16")
        self.assertNotIn("--kv-swa",models.apply(explicit,{"kv_swa":"default"})["args"])
        with self.assertRaises(ValueError):
            models.apply(cfg,{"kv_csa":"bad-format"})

    def test_unset_drafting_matches_runtime_model_default(self):
        cfg=template(["--pack","/models/step5"])
        self.assertEqual(models.settings_of(cfg)["draft"],"mtp")
        self.assertEqual(models.settings_of(template(cfg["args"],{"embedded_mtp":False}))["draft"],"none")
        self.assertEqual(models.settings_of(template([*cfg["args"],"--drafter","/models/third.gguf"]))["draft"],"external")
        disabled=template([*cfg["args"],"--draft","0"])
        self.assertEqual(models.settings_of(disabled)["draft"],"none")
        self.assertEqual(models.settings_of(models.apply(disabled,{"draft":"mtp"}))["draft"],"mtp")

    def test_unrelated_settings_keep_measured_drafting(self):
        old = template(["--pack", "/models/step5", "--drafting", "auto"])
        self.assertEqual(models.flag(models.apply(old, {"kv": "q8"})["args"], "--drafting"), "auto")
        self.assertEqual(models.flag(models.apply(old, {"draft": "external"})["args"], "--drafting"), "mtp")

    def test_step5_is_separate_engine_target(self):
        a=SimpleNamespace(model="step5",mm3_quant=None)
        self.assertIsNone(maya.model_option(a))
        self.assertEqual(maya.choose_family(a,{}),"step5")
        self.assertEqual(maya.exe_for_target("maya-step5").stem,"maya-step5")
        self.assertIn("maya-step5",maya.ENGINE_TARGETS)
        self.assertIn("maya-step5",maya.ENGINE_PROCESSES)

    def test_pack_accepts_q2_k_and_iq2_xxs_experts(self):
        from gguf_reader import TensorInfo
        from step5 import pack_gguf

        with tempfile.TemporaryDirectory() as d:
            first = Path(d) / "model.gguf"
            first.write_bytes(bytes(4096))
            dense = ["blk.0.attn_norm.weight"]
            dense.extend(f"blk.{layer}.indexer.{weight}" for layer in range(23)
                         for weight in ("q_proj.weight", "k_proj.weight", "z_proj.weight", "proj.weight",
                                        "q_norm.weight", "k_norm.weight", "k_norm.bias"))
            tensors = [TensorInfo(name,[1],0,"F32",i*4) for i,name in enumerate(dense)]
            tensors += [TensorInfo("blk.3.ffn_gate_exps.weight",[256,2,2],10,"Q2_K",1024),
                        TensorInfo("blk.3.ffn_up_exps.weight",[256,2,2],16,"IQ2_XXS",1536)]
            meta = {"general.architecture":"step35","step35.block_count":92,"step35.expert_count":352}
            with patch.object(pack_gguf,"GGUFFile",return_value=SimpleNamespace(
                    metadata=meta,tensors=tensors,data_start=0)):
                index,_ = pack_gguf.inspect(first)
                for t,block_bytes in zip(tensors[-2:],(84,66)):
                    self.assertEqual(index["tensors"][t.name]["type"],t.type_name)
                    self.assertEqual(index["tensors"][t.name]["bytes"],4*block_bytes)
                    self.assertEqual(index["tensors"][t.name]["offset"],t.offset)
                tensors[-1].shape = [128,4,2]
                with self.assertRaisesRegex(ValueError,"unsupported type or shape"):
                    pack_gguf.inspect(first)

    def test_link_keeps_complete_shard_set_in_place(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            models=root/"models";models.mkdir()
            source=root/"download";source.mkdir()
            a=source/"test-00001-of-00002.gguf"
            b=source/"test-00002-of-00002.gguf"
            vis=source/"projector.gguf"
            for p in (a,b,vis):p.write_bytes(p.name.encode())
            index={"files":[{"path":str(a)},{"path":str(b)}],"embedded_mtp":True}
            chosen={"model":{"anchor":a},"drafter":None,"vision":{"anchor":vis}}
            with patch.object(setup_local,"inspect",return_value=(index,{})):
                out=setup_local.link(maya,models,chosen)
            self.assertTrue(out["embedded_mtp"])
            for p in (a,b,vis):
                link=out["folder"]/p.name
                self.assertTrue(link.is_symlink())
                self.assertEqual(link.resolve(),p)
                self.assertEqual(p.read_bytes(),p.name.encode())

    def test_setup_writes_runnable_profile_and_preserves_choice(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            source = folder / "first.gguf"
            projector = folder / "projector.gguf"
            draft = folder / "draft.gguf"
            binary = folder / "maya-step5"
            binary.touch()
            local = {"folder": folder, "model": source, "embedded_mtp": True,
                     "drafter": draft, "vision": projector}
            args = SimpleNamespace(yes=False, model_dir=d, port=None, no_vision=False,
                                   env=[], host=None, api_key=None, drafting=None, kv=None)
            experimental = ["--adaptive-mtp", "--no-expert-batch-profile", "--no-mtp-prefill-opt", "--fused-csa", "--indexed-attention", "--cuda-graphs", "--gpu-router"]
            old = {"port": 8092, "args": ["--kv", "f16", "--kv-swa", "q8", "--kv-csa", "f16", "--chunk", "64", "--no-route-overlap", "--draft", "2", "--expert-misses", "cpu",
                                         "--expert-batch-profile", "expert-batches.bin", "--expert-batch-gpu", "1",
                                         "--expert-stage-cache-mib", "128", "--prefill-expert-cache-mib", "384",
                                         "--attention-mode", "dense", "--prefill-expert-overlap",
                                         "--prefill-cache-repeat", "--prefill-pipeline-depth", "4", "--csa-block-topk",
                                         "--layer-split", "42", "--csa-prefill-packed", *experimental],
                   "vision": {"mmproj": str(projector), "gpu": True, "max_tokens": 512},
                   "installer": {"model_dir": d, "draft_source": "external"}}
            with ExitStack() as stack:
                for name, result in {
                    "setup_models_dir": folder, "review_downloaded_model": local,
                    "check_pc": {"backend": "cuda", "gpus": [{"index": 2}, {"index": 3}]},
                    "choose_context": 8192, "tools_step": folder, "build_step": {},
                    "exe_for_target": binary, "vision_encoder_ready": True, "write_run_script": folder,
                    "parse_env": {}, "step": None, "say": None, "ok": None,
                }.items():
                    stack.enter_context(patch.object(maya, name, return_value=result))
                stack.enter_context(patch.object(maya, "ROOT", folder))
                stack.enter_context(patch.object(maya, "choose", side_effect=lambda *a:a[3]))
                stack.enter_context(patch.object(setup_local, "write", side_effect=lambda *a: {"embedded_mtp": local["embedded_mtp"]}))
                run = stack.enter_context(patch.object(setup_local.subprocess, "run",
                                                    return_value=SimpleNamespace(returncode=0, stderr="")))
                cfg = json.loads(setup_local.setup(maya,args,old).read_text())
                for embedded, external, previous, requested, mode in (
                    (True, True, {}, None, "embedded"),
                    (False, True, {}, None, "external"),
                    (False, False, {}, None, "off"),
                    (True, True, {"installer":{"model_dir":d}, "args":["--drafting","off"]}, None, "off"),
                    (True, True, {}, "off", "off"),
                ):
                    with self.subTest(embedded=embedded,external=external,previous=previous,requested=requested):
                        local.update(embedded_mtp=embedded,drafter=draft if external else None)
                        args.drafting=requested
                        fresh=json.loads(setup_local.setup(maya,args,previous).read_text())
                        flags=fresh["args"]
                        self.assertEqual(flags.count("--chunk"),1)
                        self.assertEqual(models.flag(flags,"--chunk"),"256")
                        self.assertEqual(models.flag(run.call_args.args[0],"--chunk"),"256")
                        self.assertEqual(models.flag(flags,"--kv"),"q8")
                        self.assertEqual(models.flag(flags,"--kv-swa"),"f16")
                        self.assertEqual(models.flag(flags,"--prefill-expert-cache-mib"),"384")
                        self.assertEqual(models.flag(flags,"--prefill-pipeline-depth"),"8")
                        if not previous:
                            self.assertEqual(flags.count("--indexed-attention"),1)
                            self.assertEqual(flags.count("--prefill-cache-repeat"),1)
                        batch = None if mode=="off" else str(folder/"expert-hot.mtp-batches-all.bin")
                        self.assertEqual(models.flag(flags,"--expert-batch-profile"),batch)
                        self.assertEqual(fresh["installer"]["draft_source"],mode)
                        self.assertEqual(models.flag(flags,"--drafting"),"off" if mode=="off" else "mtp")
                        self.assertEqual(models.flag(flags,"--expert-misses"),"auto")
                        self.assertEqual(models.flag(flags,"--draft"),None if mode=="off" else "3")
                        self.assertNotIn("--adaptive-mtp",flags)
                        self.assertNotIn("--no-expert-batch-profile",flags)
                        self.assertNotIn("--expert-stage-cache-mib",flags)
                        self.assertNotIn("--attention-mode",flags)
                args.drafting=None
                args.step5_attention="dense"
                args.prefill_cache_repeat=False
                disabled=json.loads(setup_local.setup(maya,args,{}).read_text())
                self.assertNotIn("--indexed-attention",disabled["args"])
                self.assertNotIn("--prefill-cache-repeat",disabled["args"])
                del args.step5_attention, args.prefill_cache_repeat
                repeat=json.loads(setup_local.setup(maya,args,disabled).read_text())
                self.assertNotIn("--prefill-cache-repeat",repeat["args"])
                self.assertNotIn("--indexed-attention",repeat["args"])
                for size in (0,256):
                    with self.subTest(stage_cache_mib=size):
                        args.expert_stage_cache_mib=size
                        updated=json.loads(setup_local.setup(maya,args,old).read_text())
                        self.assertEqual(updated["args"].count("--expert-stage-cache-mib"),1)
                        self.assertEqual(models.flag(updated["args"],"--expert-stage-cache-mib"),str(size))
                        args.prefill_expert_cache_mib=size
                        with_prefill=json.loads(setup_local.setup(maya,args,old).read_text())
                        self.assertEqual(with_prefill["args"].count("--prefill-expert-cache-mib"),1)
                        self.assertEqual(models.flag(with_prefill["args"],"--prefill-expert-cache-mib"),str(size))
                        del args.prefill_expert_cache_mib
                with self.subTest(prefill_overlap=True):
                    args.prefill_expert_overlap=True
                    updated=json.loads(setup_local.setup(maya,args,{}).read_text())
                    self.assertEqual(updated["args"].count("--prefill-expert-overlap"),1)
                    self.assertIn("--prefill-expert-overlap",run.call_args.args[0])
                with self.subTest(prefill_overlap=False):
                    args.prefill_expert_overlap=False
                    updated=json.loads(setup_local.setup(maya,args,old).read_text())
                    self.assertNotIn("--prefill-expert-overlap",updated["args"])
                del args.prefill_expert_overlap
                args.prefill_pipeline_depth=8
                args.prefill_cache_repeat=False
                args.csa_block_topk=False
                args.csa_prefill_packed=False
                updated=json.loads(setup_local.setup(maya,args,old).read_text())
                self.assertEqual(models.flag(updated["args"],"--prefill-pipeline-depth"),"8")
                self.assertEqual(updated["args"].count("--prefill-pipeline-depth"),1)
                self.assertNotIn("--prefill-cache-repeat",updated["args"])
                self.assertNotIn("--csa-block-topk",updated["args"])
                self.assertNotIn("--csa-prefill-packed",updated["args"])
                args.step5_attention="csa"
                updated=json.loads(setup_local.setup(maya,args,old).read_text())
                self.assertEqual(updated["args"].count("--attention-mode"),1)
                self.assertEqual(models.flag(updated["args"],"--attention-mode"),"csa")
                self.assertEqual(models.flag(run.call_args.args[0],"--attention-mode"),"csa")
            self.assertEqual(cfg["exe"],str(binary))
            self.assertEqual(cfg["port"],8092)
            self.assertEqual(cfg["gpu"],[2,3])
            self.assertEqual(models.flag(cfg["args"],"--chunk"),"64")
            self.assertEqual(models.flag(cfg["args"],"--kv"),"f16")
            self.assertEqual(models.flag(cfg["args"],"--kv-swa"),"q8")
            self.assertEqual(models.flag(cfg["args"],"--kv-csa"),"f16")
            self.assertEqual(models.flag(cfg["args"],"--drafter"),str(draft))
            self.assertIn("--no-route-overlap",cfg["args"])
            self.assertTrue(set(experimental).issubset(cfg["args"]))
            self.assertEqual(models.flag(cfg["args"],"--expert-misses"),"cpu")
            self.assertEqual(models.flag(cfg["args"],"--draft"),"2")
            self.assertEqual(models.flag(cfg["args"],"--expert-batch-profile"),"expert-batches.bin")
            self.assertEqual(models.flag(cfg["args"],"--expert-batch-gpu"),"1")
            self.assertEqual(models.flag(cfg["args"],"--expert-stage-cache-mib"),"128")
            self.assertEqual(models.flag(cfg["args"],"--prefill-expert-cache-mib"),"384")
            self.assertEqual(cfg["args"].count("--prefill-expert-overlap"),1)
            self.assertEqual(cfg["args"].count("--prefill-cache-repeat"),1)
            self.assertEqual(models.flag(cfg["args"],"--prefill-pipeline-depth"),"4")
            self.assertEqual(cfg["args"].count("--csa-block-topk"),1)
            self.assertEqual(cfg["args"].count("--csa-prefill-packed"),1)
            self.assertEqual(models.flag(cfg["args"],"--layer-split"),"42")
            self.assertEqual(models.flag(cfg["args"],"--attention-mode"),"dense")
            self.assertTrue(cfg["vision"]["step5_layout"])
            self.assertTrue(cfg["vision"]["gpu"])
            self.assertTrue(cfg["vision"]["resident"])
            self.assertEqual(cfg["vision"]["max_tokens"],512)
            sampling = {"temperature": 1.0, "top_p": 0.95, "top_k": 0}
            self.assertEqual(cfg["sampling"],sampling)
            self.assertEqual(server.sampling_defaults_from_config(cfg),sampling)
            self.assertIn("top_k=0",server.StrataEngine.sampling_keys(sampling,full_vocab=True).split())
            self.assertEqual(run.call_args.args[0][-1],"--plan")

    def test_vision_toggle_keeps_projector_configuration(self):
        cfg=template(["--pack","/models/step5"])
        cfg["vision"]={"exe":"/bin/maya-vision","mmproj":"/models/mmproj.gguf","step5_layout":True}
        off=models.apply(cfg,{"images":False})
        self.assertNotIn("vision",off)
        self.assertEqual(off["vision_off"],cfg["vision"])
        self.assertEqual(models.apply(off,{"images":True})["vision"],cfg["vision"])


if __name__=="__main__":
    unittest.main()
