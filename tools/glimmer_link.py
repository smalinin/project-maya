"""Create a local Muse Glimmer profile, using the template in the original GGUF."""
from pathlib import Path
import argparse
import os
import json
import re
import shlex
import subprocess
import sys

from tools import maya_quants

ROOT = Path(__file__).resolve().parents[1]


def link(model, engine, directory, gpus, context, port, *, models_dir=None, setup_api=None, options=None,
         drafter=None, vision=None, parallel=None):
    from serve.models import flag as arg_value, glimmer_parallel_args
    from tools import strata_tokenizer

    model, engine, directory = Path(model).absolute(), Path(engine).resolve(), Path(directory).resolve()
    if not gpus or min(gpus) < 0 or len(gpus) != len(set(gpus)):
        raise ValueError("choose distinct CUDA devices")
    if not 1 <= port <= 65535:
        raise ValueError("invalid TCP port")
    name = re.sub(r"[^a-zA-Z0-9._-]+", "-", model.stem).strip(".-").lower()
    if not name:
        raise ValueError("invalid GGUF file name")
    base = (models_dir or directory / "models") / name
    target = base / model.name
    cfgfile = directory / f"maya-glimmer-{name}.json"
    launcher = directory / f"run-glimmer-{name}.sh"
    if parallel is not None and not 1 <= parallel <= 8:
        raise ValueError("Glimmer supports 1 to 8 simultaneous answers")
    companions = {}
    check = [engine, "--model", model, "--max-context", str(context), "--check"]
    for flag, path in (("--dflash", drafter), ("--mmproj", vision)):
        if path:
            src = Path(path).expanduser().absolute()
            dest = base / src.name
            if dest == target or any(dest == pair[1] for pair in companions.values()):
                raise ValueError(f"duplicate GGUF file name: {src.name}")
            companions[flag] = src, dest
            check.extend([flag, src])
    subprocess.run(check, check=True)
    base.mkdir(parents=True, exist_ok=True)
    if not target.is_symlink() and not target.exists():
        target.symlink_to(model)
    if not target.samefile(model):
        raise ValueError(f"{target} already refers to another model")
    if setup_api:
        setup_api.step(6, "extracting the embedded tokenizer and template")
    for src, dest in companions.values():
        if not dest.exists() and not dest.is_symlink():
            dest.symlink_to(src)
        if not dest.samefile(src):
            raise ValueError(f"{dest} already refers to another file")
    pack = base / "maya-glimmer"
    tokenizer = pack / "tokenizer"
    strata_tokenizer.extract(target, pack)
    template = tokenizer / "chat_template.jinja"
    if not template.exists() or "assistant to=self" not in template.read_text(encoding="utf-8"):
        raise ValueError("no Muse Glimmer chat template in this GGUF")
    sampling, effort = maya_quants.MODEL_DEFAULTS["glimmer"]
    cfg = dict(exe=str(engine), backend="cuda", gpu=gpus,
               args=["--serve", "--model", str(target), "--max-context", str(context),
                     "--kv", "f16", "--chunk", "512", "--layer-split", "auto"],
               cwd=str(ROOT), tokenizer=str(tokenizer), chat_template=str(template),
               model_name=name, port=port, host="127.0.0.1", sampling=sampling,
               reasoning_effort=effort, thinking_budget=0, log=str(cfgfile.with_suffix(".log")),
               installer={"family": "glimmer", "local_model": model.name, "quant": name,
                          "model_dir": str(base), "models_dir": str(base.parent)})
    if cfgfile.exists():
        saved = json.loads(cfgfile.read_text())
        if saved.get("installer", {}).get("family") != "glimmer":
            raise ValueError(f"unrelated profile already exists at {cfgfile}")
        # Preserve manual sampler settings, host, and engine tuning on re-link.
        args = saved["args"]
        for flag, value in (("--model", target), ("--max-context", context)):
            args[args.index(flag) + 1] = str(value)
        cfg.update(saved, exe=str(engine), gpu=gpus, port=port, installer=cfg["installer"],
                   tokenizer=str(tokenizer), chat_template=str(template))
    if parallel is None:
        parallel = int(arg_value(cfg["args"], "--parallel", 1))
    args = cfg["args"] = glimmer_parallel_args(cfg["args"], parallel)
    for flag, key in (("--dflash", "local_drafter"), ("--mmproj", "local_vision")):
        while flag in args:
            i = args.index(flag)
            del args[i:i+2]
        if flag in companions:
            path = companions[flag][1]
            args.extend([flag, str(path)])
            cfg["installer"][key] = path.name
    if drafter and "--spec-draft-n-max" not in args:
        args.extend(["--spec-draft-n-max", "4"])
    if setup_api:
        setup_api.step(7, "checking VRAM")
        env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=",".join(map(str, gpus)))
        command = [engine, *cfg["args"][1:], "--gpus", ",".join(map(str, range(len(gpus)))), "--plan"]
        result = subprocess.run(command, env=env, capture_output=True, text=True)
        if result.returncode:
            raise ValueError(result.stderr.strip() or "Glimmer VRAM preflight failed")
        setup_api.say(result.stdout)
        setup_api.step(8, "the configuration and the start script")
        cfg["env"] = {**(cfg.get("env") or {}), **setup_api.parse_env(options.env)}
        if options.host:
            cfg["host"] = options.host
        if options.api_key:
            cfg["api_key"] = options.api_key
    cfgfile.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")
    if setup_api:
        return cfgfile, setup_api.write_run_script(cfgfile, port)
    python = str(Path(sys.executable).absolute())
    command = [python, "-B", str(ROOT / "serve/server.py"), "--engine", "maya", "--config", str(cfgfile), "--port", str(port)]
    launcher.write_text("#!/bin/sh\nset -eu\nexec " + shlex.join(command) + ' "$@"\n')
    launcher.chmod(0o755)
    return cfgfile, launcher


def file_role(path):
    """Recognize renamed files by GGUF metadata and characteristic tensors."""
    from tools.gguf_reader import GGUFFile
    import struct
    try:
        g = GGUFFile(path)
        md = g.metadata
        arch = md.get("general.architecture")
        shapes = {t.name: t.shape for t in g.tensors}
        if arch == "muse-glimmer" and md.get("muse-glimmer.embedding_length") == 6656:
            return "model"
        if (arch == "dflash" and md.get("dflash.target_layers") == [2, 14, 26, 38, 50]
                and md.get("tokenizer.ggml.mask_token_id") == 201818
                and shapes.get("fc.weight", [])[:2] == [33280, 6656]
                and shapes.get("selector_hidden.weight", [])[:2] == [6656, 256]):
            return "drafter"
        if (arch == "clip" and md.get("clip.vision.projector_type") == "muse-glimmer-1.5"
                and shapes.get("mm.2.weight", [])[:2] == [4096, 6656]):
            return "vision"
    except (OSError, ValueError, IndexError, KeyError, struct.error, OverflowError):
        return None


def review(api, src, found):
    roles = ("model", "drafter", "vision")
    chosen = {k: (v[0] if v else None) for k, v in found.items()}
    # A drafter changes VRAM requirements. Let the user opt in and choose its quant.
    chosen["drafter"] = None
    while True:
        rows = []
        for role in roles:
            item = chosen[role]
            label = api.review_path(item["path"], src) if item else ("Browse..." if role == "model" else "None")
            rows.append((f"{role.title()}: {label}", None, "Select a compatible GGUF or browse files."))
        rows.append(("Link files", None, "Create symbolic links without copying weights."))
        pick = api.choose("Detected model files", [f"Directory: {src}"], rows, 3 if chosen["model"] else 0, False)
        if pick == len(roles):
            if chosen["model"]:
                return {k: v["anchor"] if v else None for k, v in chosen.items()}
            api.warn("Choose a Muse Glimmer text GGUF.")
            continue
        role = roles[pick]
        item = api.review_pick_file(src, role, found[role], chosen[role], "glimmer")
        if item and file_role(item["anchor"]) != role:
            api.warn(f"{item['path'].name} is not a Glimmer {role} file")
            continue
        chosen[role] = item


def kv_gib(context, cards, chunk=512, parallel=1, full=False):
    context = (context + 255) // 256 * 256
    ring = context if full else min(context, (2048 + chunk + 16 + 255) // 256 * 256)
    work = min(39, cards)*min(ring + 512, context) if ring < context else 0
    return parallel * (13*context + 39*ring + work)/2**20


def build(api, rebuild=False, pc=None, host_compiler=None):
    """Build the engine and both static GGML targets in Glimmer's own CMake tree."""
    folder = api.ROOT / "build-glimmer"
    exe = folder / ("maya-glimmer.exe" if api.WIN else "maya-glimmer")
    cmake = api.pick_cmake()
    if not cmake:
        api.fail("Glimmer needs CMake 3.24 or newer")
    configure = [cmake, "-S", str(api.HERE), "-B", str(folder), "-DMAYA_GLIMMER_ONLY=ON",
                 "-DCMAKE_BUILD_TYPE=Release"]
    nvcc = (pc or {}).get("nvcc")
    if nvcc:
        configure.extend([f"-DCMAKE_CUDA_COMPILER={nvcc}", *api.toolkit_root_defs(nvcc)])
    if host_compiler:
        configure.append(f"-DCMAKE_CUDA_HOST_COMPILER={host_compiler}")
    if pc:
        archs = sorted({int(x) for x in pc["archs"]})
        # The default covers both RTX 30 and RTX 40 profiles in one build.
        cuda_archs = "86-real;89" if set(archs) <= {86, 89} and 89 in archs else api.arch_setting(archs)
        configure.append(f"-DCMAKE_CUDA_ARCHITECTURES={cuda_archs}")
    # As in the other CUDA builds, leave room for several GiB per nvcc process.
    jobs = max(1, min((os.cpu_count() or 4) // 2, int(api.mem_gb()[1] // 4)))
    cmd = [cmake, "--build", str(folder), "--target", "maya-glimmer", "--parallel", str(jobs)]
    if rebuild:
        cmd.append("--clean-first")
    stopped = api.cmake_steps(configure, cmd, dict(os.environ), "build-glimmer.bat",
                              nvcc=nvcc, what="Muse Glimmer", log="build-glimmer.log")
    if stopped or not exe.is_file():
        api.fail(f"Cannot build maya-glimmer while {stopped or 'linking'}")
    return exe


def refresh(api, cfg):
    exe = Path(cfg["exe"])
    if exe.resolve().parent != (api.ROOT / "build-glimmer").resolve():
        return
    sources = [api.HERE / "cmake/glimmer.cmake", api.HERE / "CMakeLists.txt",
               *api.HERE.glob("src/glimmer/*"), *api.HERE.glob("include/maya/artifact/*hpp"),
               *(api.HERE / "third_party/ggml-glimmer").rglob("*")]
    built = exe.stat().st_mtime if exe.is_file() else 0
    if not built or any(p.is_file() and p.stat().st_mtime > built for p in sources
                        if p.suffix in (".c", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".cmake", ".in")
                        or p.name == "CMakeLists.txt"):
        build(api)


def setup(api, a, prev):
    if a.backend not in (None, "cuda", "auto"):
        api.fail("The Glimmer runtime requires CUDA")
    models = api.setup_models_dir(a, prev)
    inst = prev.get("installer") or {}
    if a.model_dir:
        src = Path(a.model_dir).expanduser().absolute()
        if src.is_file():
            local = {"model": src}
        elif not src.is_dir():
            api.fail(f"{src} is not a directory or GGUF file")
        elif a.yes:
            candidates = api.review_candidates(src, "glimmer")["model"]
            if len(candidates) != 1:
                api.fail("Choose a single Muse Glimmer GGUF with --model-dir or use interactive setup")
            local = {"model": candidates[0]["anchor"]}
        else:
            local = api.review_downloaded_model(a, src, models, "glimmer")
    elif a.yes:
        if not inst.get("model_dir"):
            api.fail("Glimmer needs a local model. Use --model-dir with a path to the text GGUF.")
        local = {"model": Path(inst["model_dir"]) / inst["local_model"]}
    else:
        local = api.choose_with_add(a, "Which Muse Glimmer files?", ["F16 KV. Optional DFlash-2 and image/video projector."],
                                    [], 0, False, models, "glimmer")
    if not isinstance(local, dict):
        return None
    model = local["model"]
    old = prev if model.name == inst.get("local_model") else {}
    for role, flag, arg in (("drafter", "--dflash", "glimmer_draft"), ("vision", "--mmproj", "glimmer_mmproj")):
        override = getattr(a, arg, None)
        if override is not None:
            local[role] = None if override.lower() in ("off", "none") else Path(override).expanduser()
        elif role not in local:
            local[role] = api.flag_value(old.get("args", []), flag)
        if local[role] and file_role(local[role]) != role:
            api.fail(f"Not a compatible Glimmer {role} GGUF: {local[role]}")
    a.gpus_before = old.get("gpu")
    pc = api.check_pc(a, "glimmer")
    if pc["backend"] != "cuda":
        api.fail("The Glimmer runtime requires CUDA")
    ids = [g["index"] for g in pc["gpus"]]
    api.step(2, "your choices")
    if a.kv not in (None, "auto", "f16"):
        api.fail("Glimmer supports --kv f16")
    old_args = old.get("args", [])
    parallel = a.parallel
    if parallel is None:
        previous = int(api.flag_value(old_args, "--parallel") or 1)
        if a.yes:
            parallel = previous
        else:
            parallel = 1 + api.choose("Answers at once?",
                ["Each request has the full context and a private KV cache. Model weights are shared."],
                [(str(n), None, f"Allow up to {n} simultaneous requests.") for n in range(1, 9)],
                previous - 1, False)
    chunk = int(api.flag_value(old_args, "--chunk") or 512)
    full = "--swa-full" in old_args
    sizes = [8192 << i for i in range(8)]
    ctx = api.choose_context(a, int(api.flag_value(old.get("args", []), "--max-context") or 0),
                             sizes, 8192, {n: f"{kv_gib(n, len(ids), chunk, parallel, full):.2f} GiB F16 KV total"
                                           for n in sizes})
    api.step(3, "Python packages and build tools")
    packages = ["numpy", "jinja2", "regex", "pyyaml", "requests", "psutil", "jsonschema", "cmake"]
    if local["vision"]:
        packages += ["pillow", "av"]
    api.S.pip_install(packages, "Glimmer dependencies")
    api.step(4, "the engine")
    engine = build(api, a.rebuild, pc, a.host_compiler)
    api.step(5, "the local GGUF model")
    try:
        cfg, _ = link(model, engine, api.ROOT, ids, ctx, a.port or old.get("port", 8080),
                      models_dir=models, setup_api=api, options=a, drafter=local["drafter"], vision=local["vision"],
                      parallel=parallel)
    except (OSError, ValueError, subprocess.CalledProcessError) as e:
        api.fail(str(e))
    api.ok(f"config: {cfg}")
    return cfg


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", type=Path)
    ap.add_argument("--dflash", type=Path)
    ap.add_argument("--mmproj", type=Path)
    ap.add_argument("--engine", type=Path, default=ROOT / "build-glimmer/maya-glimmer")
    ap.add_argument("--directory", type=Path, required=True)
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--parallel", type=int, choices=range(1, 9))
    ap.add_argument("--context", type=int, default=8192)
    ap.add_argument("--port", type=int, default=8080)
    a = ap.parse_args()
    print(*link(a.model, a.engine, a.directory, [int(i) for i in a.gpus.split(",")], a.context, a.port, drafter=a.dflash,
                vision=a.mmproj, parallel=a.parallel), sep="\n")
