"""Link Ergo's local GGUFs and write a profile for Maya's native engine."""
from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import subprocess
import time

from gguf_reader import GGUFFile
from ergo.tokenizer import check_export, write


GGUF_FTYPE_MOSTLY_IQ2_XXS = 19


def role(path: Path):
    # Other parts need no tokenizer or architecture metadata.
    import re
    match = re.search(r"-(\d{5})-of-\d{5}\.gguf$", path.name, re.I)
    if path.suffix.casefold() != ".gguf" or (match and match[1] != "00001"):
        return None
    try:
        g = GGUFFile(path)
        m = g.metadata
        if m.get("general.architecture") == "ergo" and m.get("split.no", 0) == 0:
            return "model"
        if m.get("general.architecture") == "dflash" and m.get("split.count", 1) == 1 and \
                m.get("dflash.target_layers") and m.get("dflash.embedding_length") == 8192 and \
                m.get("tokenizer.ggml.mask_token_id") is not None and \
                {"fc.weight", "markov_w1.weight", "markov_w2.weight"} <= {t.name for t in g.tensors}:
            return "drafter"
    except (OSError, ValueError, TypeError, KeyError, IndexError, struct.error):
        pass
    return None


def link(api, models, chosen):
    first = chosen["model"]["anchor"]
    drafter = chosen["drafter"]["anchor"] if chosen.get("drafter") else None
    try:
        if role(first) != "model":
            raise ValueError(f"{first.name}: expected the first Ergo GGUF")
        if chosen.get("vision"):
            raise ValueError("Ergo does not have a vision encoder")
        if drafter and role(drafter) != "drafter":
            raise ValueError(f"{drafter.name}: expected a compatible Ergo DSpark GGUF")
        paths = api.shard_set(first)
        root = GGUFFile(first).metadata
        if drafter and GGUFFile(drafter).metadata.get("tokenizer.ggml.tokens") != root.get("tokenizer.ggml.tokens"):
            raise ValueError(f"{drafter.name}: DSpark vocabulary does not match the model")
        count = root.get("split.count", 1)
        if len(paths) != count:
            raise ValueError(f"{first.name}: expected all {count} GGUF parts")
        for idx, part in enumerate(paths[1:], 1):
            m = GGUFFile(part).metadata
            if (m.get("split.no"), m.get("split.count")) != (idx, count):
                raise ValueError(f"{part.name}: mismatched Ergo shard metadata")
    except (OSError, ValueError, KeyError, TypeError, struct.error) as error:
        api.warn(str(error))
        return None
    files = paths + ([drafter] if drafter else [])
    folder = api.local_model_folder(models, first, "Ergo", files)
    for path in files:
        _, why = api.MI.link_file(path, folder/path.name)
        if why:
            api.warn(why)
            return None
    api.ok(f"linked {len(files)} Ergo GGUF files in {folder}")
    return {"folder": folder, "model": folder/first.name,
            "drafter": folder/drafter.name if drafter else None}


def local_asset(api, yes, source, question, candidates, validate, hint):
    """Find a colocated sidecar or ask for an existing file without copying it."""
    found = {}
    for path in candidates:
        try:
            asset = validate(path)
            found[asset.resolve()] = asset
        except (OSError, ValueError, TypeError, KeyError, IndexError, struct.error):
            continue
    paths = list(found.values())
    if len(paths) == 1:
        return paths[0]
    if yes:
        api.fail(f"{question}: {'more than one candidate' if paths else 'no compatible file found'}", hint)
    if paths:
        rows = [(path.name, None, str(path)) for path in paths]
        rows.append(("Browse files...", None, hint))
        pick = api.choose(question, [f"Directory: {source}"], rows, len(paths), False)
        if pick < len(paths):
            return paths[pick]
    answer = ""
    while True:
        answer = api.S.ask_text(question, answer, file_root=source)
        if not answer:
            api.fail(f"{question}: no file selected", hint)
        try:
            path = (source/Path(answer).expanduser()).absolute()
            return validate(path)
        except (OSError, ValueError, TypeError, KeyError, IndexError, struct.error) as error:
            api.warn(str(error))
            if api.S.UI is not None and hasattr(api.S.UI, "retry_text"):
                api.S.UI.retry_text(question)


def rht_assets(api, yes, model, metadata, basis, tokenizer):
    source = model.resolve().parent
    roots = list(dict.fromkeys((model.parent, source)))
    if basis is None:
        def validate_basis(path):
            with path.open("rb") as f:
                header = f.readline(128).split()
            seed = str(metadata.get("magnitude.input_basis.seed")).encode("ascii")
            if header != [b"MAYA-ERGO-RHT256", b"1", seed]:
                raise ValueError(f"{path}: invalid or mismatched Ergo RHT256 header")
            return path

        basis = local_asset(api, yes, source, "Ergo RHT256 basis file",
                            (p for root in roots for p in sorted(root.glob("*.rht256"))), validate_basis,
                            "put the .rht256 sidecar for these exact weights next to the first GGUF")

    if tokenizer:
        tokenizer = Path(tokenizer)
        check_export(model, tokenizer)
    elif metadata.get("tokenizer.ggml.model") != "llama" or "tokenizer.ggml.scores" not in metadata:
        def validate_tokenizer(path):
            if path.name == "ergo_spm.json" and path.is_file():
                directory = path.parent
            elif path.is_dir():
                directory = path
            else:
                raise ValueError(f"{path}: select the exported ergo_spm.json")
            check_export(model, directory)
            return directory

        tokenizer = local_asset(api, yes, source, "Exported Ergo tokenizer (ergo_spm.json)",
                                (d/"ergo_spm.json" for root in roots
                                 for d in (root, root/"maya-ergo-tokenizer", root/"tokenizer")),
                                validate_tokenizer,
                                "put a compatible SPM export under tokenizer/ next to the first GGUF")
    return basis, tokenizer


def setup(api, a, prev):
    if getattr(a,"backend",None) in ("hip","metal"):
        api.fail("the Ergo runtime requires NVIDIA CUDA")
    drafting = getattr(a,"drafting",None)
    if drafting not in (None,"off","on"):
        api.fail("Ergo DSpark supports --drafting on or off")
    if getattr(a,"kv",None) not in (None,"f16"):
        api.fail("this Ergo runtime supports F16 KV only")
    models = api.setup_models_dir(a,prev)
    inst = prev.get("installer") or {}
    if a.model_dir:
        src = Path(a.model_dir).expanduser().absolute()
        if not src.is_dir():
            api.fail(f"{src} is not a directory")
        if a.yes:
            candidates = api.review_candidates(src, "ergo")
            if len(candidates["model"]) != 1:
                api.fail(f"{src}: select a folder with one Ergo GGUF set")
            linked_before = inst.get("dspark_file")
            selected = next((p for p in candidates["drafter"] if p["anchor"].name == linked_before), None)
            if selected is None and drafting == "on" and candidates["drafter"]:
                selected = min(candidates["drafter"], key=lambda p: ("q8_0" not in p["anchor"].name.lower(),
                                                                     p["anchor"].name.lower()))
            local = link(api,models,{"model":candidates["model"][0],"drafter":selected})
        else:
            local = api.review_downloaded_model(a, src, models, "ergo")
    elif a.yes and inst.get("model_dir") and inst.get("local_model"):
        folder = Path(inst["model_dir"])
        snapshot = inst.get("dspark_file")
        local = {"folder": folder, "model": folder/inst["local_model"],
                 "drafter": folder/snapshot if snapshot and (folder/snapshot).is_file() else None}
    elif a.yes:
        api.fail("Ergo needs a local model directory","pass --model-dir <folder>")
    else:
        local = api.choose_with_add(a,"Which Ergo files?",["Choose local Ergo GGUF files."],[],0,False,models,"ergo")
    if not isinstance(local,dict):
        return None

    folder, model = local["folder"], local["model"]
    drafter = local.get("drafter")
    old = prev if str(folder) == inst.get("model_dir") else {}
    args = old.get("args") or []
    active_draft = drafting == "on" or (drafting is None and bool(api.flag_value(args,"--dspark")))
    if drafter and drafting is None and not a.yes:
        modes = [("Off", None, "Generate only with Ergo."), ("DSpark (experimental)", None,
                 "Verify draft proposals serially. This mode is for correctness testing.")]
        active_draft = api.choose("Drafting?", [f"Linked drafter: {drafter.name}"], modes,
                                  int(active_draft), False) == 1
    if active_draft and not drafter:
        api.fail("Ergo DSpark requires a linked drafter","choose the DSpark GGUF in Add downloaded model")
    a.gpus_before = prev.get("gpu")
    pc = api.check_pc(a,"ergo")
    api.step(2,"your choices")
    previous_context = int(api.flag_value(args, "--max-context") or 0) or None
    if a.yes and previous_context == 128000 and not a.context:
        # Existing 125K profiles may use calibration recorded for 128000 tokens.
        ctx = previous_context
    else:
        ctx = api.choose_context(a, previous_context, (8192, 16384, 32768, 65536, 131072, 262144, 524288), 8192)
    llama = api.tools_step(a)
    build = api.build_step(a,pc,llama,"maya-ergo")
    exe = api.exe_for_target("maya-ergo")
    if not exe.is_file():
        api.fail(f"the Ergo runtime was not built ({exe})")
    api.step(5,"the local GGUF model")
    command = ["--gguf",str(model),"--max-context",str(ctx),
               "--expert-cache-slots","96","--prefill-batch","32"]
    api.keep_args(args,command,("--reserve-mib","--layer-split","--prefill-batch","--draft-verify",
                                "--draft-max","--draft-min-confidence","--expert-profile","--expert-profile-save",
                                "--expert-cache-slots","--prefill-expert-cache-slots","--prefill-attention","--prefill-pipeline",
                                "--prefill-experts","--prefill-mxfp8","--rht-basis","--expert-residency"))
    basis = api.flag_value(command,"--rht-basis")
    tokenizer = None
    try:
        metadata = GGUFFile(model).metadata
        if metadata.get("magnitude.input_basis.kind") == "rht256" or basis:
            basis, tokenizer = rht_assets(api, a.yes, model, metadata, basis, old.get("tokenizer"))
            api.set_arg(command, "--rht-basis", str(basis))
    except (OSError, ValueError, TypeError, KeyError, IndexError, struct.error) as error:
        api.fail(str(error))
    compact = isinstance(metadata.get("ergo.expert_count"), list)
    iq2_xxs = not compact and metadata.get("general.file_type") == GGUF_FTYPE_MOSTLY_IQ2_XXS
    tuned_placement = compact or iq2_xxs
    if compact and api.flag_value(args, "--prefill-batch") is None:
        api.set_arg(command, "--prefill-batch", "256")
    elif iq2_xxs and not old:
        api.set_arg(command, "--prefill-batch", "512")
    if tuned_placement:
        for flag, value in (("--reserve-mib", "2048"), ("--layer-split", "auto"),
                            ("--expert-residency", "profile")):
            if api.flag_value(command, flag) is None:
                command += [flag, value]
    if (basis or tuned_placement) and not (
            api.flag_value(command,"--expert-profile") or api.flag_value(command,"--expert-profile-save")):
        command += ["--expert-profile-save",str(folder/"ergo-expert-hot.txt")]
    if active_draft:
        command += ["--dspark",str(drafter)]
    if getattr(a,"vram_reserve_mib",None) is not None:
        api.set_arg(command,"--reserve-mib",a.vram_reserve_mib)
    if getattr(a,"layer_split",None):
        api.set_arg(command,"--layer-split",a.layer_split)
    ids = [g["index"] for g in pc["gpus"]]
    try:
        batch = int(api.flag_value(command,"--prefill-batch"))
    except (TypeError, ValueError):
        batch = 0  # Let --plan report an invalid explicit batch size.
    if batch > 1:
        if api.flag_value(command,"--prefill-attention") is None and metadata.get("ergo.attention.key_length") == 128:
            command += ["--prefill-attention","batched"]
        if (len(ids) > 1 and not active_draft
                and api.flag_value(command,"--prefill-pipeline") is None):
            command += ["--prefill-pipeline","8" if tuned_placement else "2"]
        if api.flag_value(command,"--prefill-experts") is None:
            command += ["--prefill-experts","grouped"]
        if basis and api.flag_value(command,"--prefill-mxfp8") is None:
            command += ["--prefill-mxfp8","grouped"]
    engine_env = dict(old.get("env") or {})
    if iq2_xxs:
        engine_env.setdefault("MAYA_ERGO_GPU_ROUTER", "1")
        engine_env.setdefault("MAYA_ERGO_TG_GRAPHS", "1")
        # A helper ties the profile to specific layers and GPUs. Enable it by explicit request.
        engine_env.pop("MAYA_ERGO_TG_SHARED_FFN", None)
    if metadata.get("ergo.attention.key_length") == 128:
        engine_env.setdefault("MAYA_ERGO_TG_KV_SPLIT_MIN", "8192")
    engine_env.update(api.parse_env(a.env))
    env = {**os.environ, **engine_env, "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
           "CUDA_VISIBLE_DEVICES": ",".join(map(str,ids))}
    result = subprocess.run([str(exe),*command,"--plan"],env=env,capture_output=True,text=True)
    if result.returncode:
        api.fail("Ergo memory preflight failed: "+(result.stderr.strip().splitlines() or ["unknown error"])[-1],
                 "select more GPUs, a smaller context, or adjust the layer split")
    for line in result.stdout.splitlines():
        api.say("  " + line)
    # Keep optional TG calibration for startup, where stale traces fall back safely.
    api.keep_args(args,command,("--tg-split-profile",))
    if (iq2_xxs and len(ids) > 1 and not active_draft
            and api.flag_value(command, "--layer-split") == "auto"
            and api.flag_value(command, "--tg-split-profile") is None):
        roots = [folder, model.resolve().parent]
        if basis:
            roots.append(Path(basis).resolve().parent)
        for root in roots:
            calibration = root / "ergo-tg-split-calibration.tg"
            if calibration.is_file():
                command += ["--tg-split-profile", str(calibration.resolve())]
                break
    api.step(6,"the tokenizer and chat template")
    if tokenizer is None:
        tokenizer = folder/"maya-ergo-tokenizer"
        try:
            write(model,tokenizer)
        except (ValueError, KeyError, OSError) as exc:
            api.fail(str(exc))
    api.step(7,"DSpark with serial verification" if active_draft else "text generation without a drafter")
    api.step(8,"the configuration and the start script")
    cfg_path = api.ROOT/f"maya-{folder.name.lower()}.json"
    out = {"exe":str(exe),"args":command,"cwd":str(api.ROOT),"tokenizer":str(tokenizer),
           "model_name":folder.name.lower(),"backend":"cuda","gpu":ids,"port":a.port or 8080,
           "log":str(cfg_path.with_suffix(".log")), "sampling":{"temperature":1.0,"top_p":.95,"top_k":0},
           "lib_dirs":build.get("lib_dirs") or old.get("lib_dirs") or [],
           "env":engine_env,
           "installer":{"family":"ergo","quant":folder.name,"model_dir":str(folder),"models_dir":str(models),
                        "local_model":model.name,"written":time.strftime("%Y-%m-%d %H:%M")}}
    if drafter:
        out["installer"]["dspark_file"] = drafter.name
    api.keep_server_settings(out,old,a)
    api.keep_thinking_budget(out,old)
    if a.host:
        out["host"] = a.host
    if a.api_key:
        out["api_key"] = a.api_key
    cfg_path.write_text(json.dumps(out,indent=1)+"\n",encoding="utf-8")
    api.ok(f"config: {cfg_path}")
    api.ok(f"start script: {api.write_run_script(cfg_path,out['port'])}")
    return cfg_path
