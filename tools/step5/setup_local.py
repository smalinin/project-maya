"""Step-5's local setup, using Maya's existing file review and build screens."""
from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import subprocess
import time

from step5.pack_gguf import inspect, write


def link(api, models, chosen):
    first = chosen["model"]["anchor"]
    draft = chosen["drafter"]["anchor"] if chosen.get("drafter") else None
    vision = chosen["vision"]["anchor"] if chosen.get("vision") else None
    try:
        index, _ = inspect(first, draft, vision)
    except (OSError, ValueError, KeyError, TypeError, struct.error) as e:
        api.warn(str(e))
        return None
    parts = [Path(f["path"]) for f in index["files"]]
    selected = parts + [f for f in (draft, vision) if f]
    if len({f.name.casefold() for f in selected}) != len(selected):
        api.warn("choose files with distinct names")
        return None
    dest = api.local_model_folder(models, first, "Step-5", selected)
    for f in selected:
        _, why = api.MI.link_file(f, dest/f.name)
        if why:
            api.warn(why)
            return None
    api.ok(f"linked {len(selected)} Step-5 files in {dest}")
    return {"folder": dest, "model": dest/first.name, "drafter": dest/draft.name if draft else None,
            "vision": dest/vision.name if vision else None, "embedded_mtp": index["embedded_mtp"]}


def setup(api, a, prev):
    if getattr(a,"backend",None) in ("hip","metal"):
        api.fail("the Step-5 runtime requires NVIDIA CUDA")
    stage_cache = getattr(a,"expert_stage_cache_mib",None)
    if stage_cache is not None and not 0 <= stage_cache <= 1024:
        api.fail("the Step-5 expert staging cache must be 0..1024 MiB")
    prefill_cache = getattr(a,"prefill_expert_cache_mib",None)
    if prefill_cache is not None and not 0 <= prefill_cache <= 1024:
        api.fail("the Step-5 prefill expert cache must be 0..1024 MiB")
    depth = getattr(a,"prefill_pipeline_depth",None)
    if depth is not None and not 2 <= depth <= 8:
        api.fail("the Step-5 prefill pipeline depth must be 2..8")
    models = api.setup_models_dir(a,prev)
    inst = prev.get("installer") or {}
    if a.model_dir:
        src=Path(a.model_dir).expanduser().absolute()
        if not src.is_dir():
            api.fail(f"{src} is not a directory")
        if a.yes:
            candidates=api.review_candidates(src,"step5")
            if len(candidates["model"])!=1:
                api.fail(f"{src}: select a folder with one Step-5 GGUF set")
            chosen={k: v[0] if v else None for k,v in candidates.items()}
            if len(candidates["vision"])>1:
                chosen["vision"]=next((c for c in candidates["vision"] if "q8_0" in c["path"].name.lower()),
                                      chosen["vision"])
            local=link(api,models,chosen)
        else:
            local=api.review_downloaded_model(a,src,models,"step5")
    elif a.yes and inst.get("model_dir"):
        src=Path(inst["model_dir"])
        args=prev.get("args") or []
        model=src/inst["local_model"]
        d=api.flag_value(args,"--drafter") or inst.get("local_drafter")
        v=(prev.get("vision") or prev.get("vision_off") or {}).get("mmproj")
        old_index,_=inspect(model,Path(d) if d else None,Path(v) if v else None)
        local={"folder":src,"model":model,"drafter":Path(d) if d else None,"vision":Path(v) if v else None,
               "embedded_mtp":old_index["embedded_mtp"]}
    elif a.yes:
        api.fail("Step-5 needs a local model directory","pass --model-dir <folder>")
    else:
        local=api.choose_with_add(a,"Which Step-5 files?",["Choose the local Step-5 GGUF files."],[],0,False,
                                  models,"step5")
    if not isinstance(local,dict):
        return None

    d,model=local["folder"],local["model"]
    same=inst.get("model_dir")==str(d)
    old=prev if same else {}
    args=old.get("args") or []
    a.gpus_before=prev.get("gpu")
    pc=api.check_pc(a,"step5")
    if pc.get("backend")!="cuda":
        api.fail("the Step-5 runtime requires NVIDIA CUDA")
    api.step(2,"your choices")
    ctx=api.choose_context(a,int(api.flag_value(args,"--max-context") or 0) or None,
                           (8192,16384,32768,65536,128000,131072,144000),32768)
    kv=getattr(a,"kv",None) or api.flag_value(args,"--kv") or "q8"
    if kv in ("q8_0","int8"):kv="q8"
    if kv not in ("f16","q8"):
        api.fail("Step-5 supports F16 and Q8_0 KV")
    drafter=local.get("drafter")
    opts=[("Off",None,"Generate every token with the full model.")]
    modes=["off"]
    if local.get("embedded_mtp"):
        opts.append(("Embedded MTP",None,"Use the model's three trained MTP blocks."))
        modes.append("embedded")
    if drafter:
        opts.append((f"External MTP: {drafter.name}",None,"Use the selected compatible MTP GGUF."))
        modes.append("external")
    how=getattr(a,"drafting",None)
    default=modes[1] if len(modes)>1 else "off"
    previous=inst.get("draft_source") if same else None
    if api.flag_value(args,"--drafting")=="off":
        previous="off"
    elif previous not in modes and api.flag_value(args,"--drafter"):
        previous="external"
    before=previous if previous in modes else default
    if how=="off":mode="off"
    elif how in ("mtp","on","auto","measure"):
        mode=before if before!="off" else default
    elif how:
        api.fail("Step-5 supports MTP drafting")
    else:
        mode=modes[api.choose("Drafting?",["Choose how Step-5 drafts tokens."],opts,
                              modes.index(before) if before in modes else 0,a.yes)]
    llama=api.tools_step(a)
    meta=api.build_step(a,pc,llama,"maya-step5")
    exe=api.exe_for_target("maya-step5")
    if not exe.is_file():
        api.fail(f"the Step-5 runtime was not built ({exe})")
    api.step(5,"the local GGUF model")
    api.ok(f"model: {model.name}")
    api.step(6,"the pack")
    pack=d/"maya-step5"
    vision_file=None if a.no_vision else local.get("vision")
    active_drafter=drafter if mode=="external" else None
    index=write(model,pack,drafter,vision_file)
    command=["--pack",str(pack),"--max-context",str(ctx),"--kv",kv,"--drafting","off" if mode=="off" else "mtp",
             "--profile",str(pack/"expert-hot.bin")]
    automatic=mode!="off" and (how in ("auto","measure") or
                                  (how is None and api.flag_value(args,"--drafting")=="auto"))
    if automatic:
        from strata_tokenizer import Tokenizer
        from serve.frontend import ChatTemplate
        tok=Tokenizer.from_dir(pack/"tokenizer")
        tpl=ChatTemplate(pack/"tokenizer"/"chat_template.jinja")
        prompt=tpl.render([{"role":"user","content":"Explain in one short paragraph why a bicycle stays balanced while moving."}])
        (pack/"draft-calibration.ids").write_text(",".join(map(str,tok.encode(prompt,parse_special=True)))+"\n")
        api.set_arg(command,"--drafting","auto")
    if active_drafter:
        command+=["--drafter",str(active_drafter)]
    api.keep_args(args,command,("--chunk","--cpu-threads","--reserve-mib","--draft","--expert-misses","--expert-stage-cache-mib",
                                "--prefill-expert-cache-mib","--prefill-pipeline-depth","--layer-split"))
    for kind in ("swa", "csa"):
        flag = "--kv-" + kind
        value = getattr(a, "step5_kv_" + kind, None) or api.flag_value(args, flag)
        if value is None and kind == "swa":
            value = "f16"
        if value is not None:
            if value not in ("f16", "q8"):
                api.fail(f"Step-5 {flag} must be f16 or q8")
            command += [flag, value]
    if "--bf16-boundaries" in args:
        command.append("--bf16-boundaries")
    if verify := api.flag_value(args, "--mtp-verify"):
        command += ["--mtp-verify", verify]
    attention = getattr(a,"step5_attention",None) or api.flag_value(args,"--attention-mode")
    if attention in ("csa","dense"):
        command+=["--attention-mode",attention]
    if stage_cache is not None:
        api.set_arg(command,"--expert-stage-cache-mib",str(stage_cache))
    if prefill_cache is not None or "--prefill-expert-cache-mib" not in command:
        api.set_arg(command,"--prefill-expert-cache-mib",384 if prefill_cache is None else prefill_cache)
    if depth is not None or "--prefill-pipeline-depth" not in command:
        api.set_arg(command,"--prefill-pipeline-depth",8 if depth is None else depth)
    for flag in ("--prefill-expert-overlap","--prefill-cache-repeat","--csa-block-topk","--csa-prefill-packed"):
        enabled = getattr(a,flag[2:].replace("-","_"),None)
        if enabled is None:
            enabled = flag in args or (not old and flag == "--prefill-cache-repeat")
        if enabled:
            command.append(flag)
    if "--expert-misses" not in command:
        command+=["--expert-misses","auto"]
    if mode!="off" and "--draft" not in command:
        command+=["--draft","3"]
    command += [flag for flag in ("--separate-experts", "--no-prefill-pipeline", "--no-mtp-prefill-opt", "--no-route-overlap", "--no-learn", "--no-expert-batch-profile",
                                          "--adaptive-mtp", "--fused-csa", "--indexed-attention", "--cuda-graphs", "--gpu-router") if flag in args]
    if not old and attention != "dense":
        command.append("--indexed-attention")
    api.keep_args(args,command,("--profile","--expert-batch-profile","--expert-batch-gpu"))
    if mode != "off" and not any(flag in command for flag in ("--expert-batch-profile","--no-expert-batch-profile")):
        command += ["--expert-batch-profile",str(d/"expert-hot.mtp-batches-all.bin")]
    if "--chunk" not in command:
        command+=["--chunk","256"]
    ids=[g["index"] for g in pc["gpus"]]
    env=dict(os.environ,CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_VISIBLE_DEVICES=",".join(map(str,ids)))
    result=subprocess.run([str(exe),*command,"--plan"],env=env,capture_output=True,text=True)
    if result.returncode:
        api.fail("Step-5 memory preflight failed: "+(result.stderr.strip().splitlines() or ["unknown error"])[-1],
                 "select more GPUs, a smaller context, or Q8 KV")
    for line in result.stderr.splitlines():
        api.say("  "+line.removeprefix("INFO "))
    api.step(7,"images and drafting")
    vision=None
    if vision_file and api.vision_encoder_ready(a,pc,meta,llama):
        vision={"exe":str(api.VEXE),"model":str(model),"mmproj":str(vision_file),"gpu":False,"step5_layout":True}
        old_vision=old.get("vision") or old.get("vision_off") or {}
        if str(vision_file)==old_vision.get("mmproj"):
            for name in ("gpu","max_tokens","threads","no_flash_attn"):
                if name in old_vision:
                    vision[name]=old_vision[name]
        if vision["gpu"]:
            vision["resident"]=True
    api.step(8,"the configuration and the start script")
    cfg_path=api.ROOT/f"maya-{d.name.lower()}.json"
    out={"exe":str(exe),"args":command,"cwd":str(api.ROOT),"tokenizer":str(pack/"tokenizer"),
         "model_name":d.name.lower(),"backend":"cuda","gpu":ids,"port":a.port or 8080,"log":str(cfg_path.with_suffix(".log")),
         "sampling":{"temperature":1.0,"top_p":.95,"top_k":0},"reasoning_effort":"auto",
         "lib_dirs":meta.get("lib_dirs") or old.get("lib_dirs") or [],
         "env":{**(old.get("env") or {}),**api.parse_env(a.env)},
         "installer":{"family":"step5","quant":d.name,"model_dir":str(d),"models_dir":str(models),
                      "local_model":model.name,"local_drafter":str(drafter) if drafter else None,
                      "embedded_mtp":index["embedded_mtp"],"draft_source":mode,
                      "written":time.strftime("%Y-%m-%d %H:%M")}}
    api.keep_server_settings(out,old,a)
    api.keep_thinking_budget(out,old)
    if a.host:out["host"]=a.host
    if a.api_key:out["api_key"]=a.api_key
    if vision:
        out["vision_off" if old.get("vision_off") and vision_file == Path(old["vision_off"]["mmproj"]) else "vision"] = vision
    elif a.no_vision and (old.get("vision") or old.get("vision_off")):
        out["vision_off"] = old.get("vision") or old.get("vision_off")
    cfg_path.write_text(json.dumps(out,indent=1)+"\n",encoding="utf-8")
    api.ok(f"config: {cfg_path}")
    api.ok(f"start script: {api.write_run_script(cfg_path,out['port'])}")
    return cfg_path
