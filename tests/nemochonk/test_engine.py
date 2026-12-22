#!/usr/bin/env python3
"""Parity test of maya-nemochonk (CPU and CUDA) on the tiny synthetic NemoChonk GGUF (trunk + MTP).

Builds the tiny GGUF/checkpoint with tools/nemochonk/make_tiny_gguf.py, runs:
  1) Trunk logits parity against tests/nemochonk/ref_nemochonk.py
  2) Inline MTP + sidecar mtp-*.gguf tests via nc_test_mtp (CPU & CUDA parity + spec_decoder + restore points)
  3) --serve protocol test with MTP enabled (GEN spec=4 spec_mtp=1 vs spec=1)
"""
from __future__ import annotations

import argparse
import gc
import os
import pathlib
import struct
import subprocess
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "nemochonk"))
sys.path.insert(0, str(ROOT / "tests" / "nemochonk"))
import make_tiny_gguf  # noqa: E402
import ref_nemochonk as R  # noqa: E402


def run_serve_gen(engine: str, gguf: pathlib.Path, backend: str, mtp_arg: pathlib.Path | None,
                  drafting: str, gen_line: str) -> tuple[list[int], str]:
    cmd = [engine, "--serve", "--model", str(gguf), "--backend", backend, "--kv", "f32",
           "--max-context", "64", "--drafting", drafting, "--spec-min-p", "0"]
    if backend in ("cuda", "hip", "sycl"):
        cmd += ["--gpus", "0"]
    if mtp_arg is not None:
        cmd += ["--mtp", str(mtp_arg)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert p.stdin is not None and p.stdout is not None
    toks = []
    dp_line = ""
    while True:
        line = p.stdout.readline()
        if not line:
            break
        if line.startswith("READY "):
            p.stdin.write(gen_line + "\n")
            p.stdin.flush()
            break
    while True:
        line = p.stdout.readline()
        if not line:
            break
        if line.startswith("T "):
            toks.append(int(line.split()[1]))
        elif line.startswith("DP "):
            dp_line = line.strip()
        elif line.startswith("DONE "):
            break
    p.stdin.write("QUIT\n")
    p.stdin.flush()
    p.wait(timeout=30)
    return toks, dp_line


def check_parallel_mtp(engine: str, gguf: pathlib.Path, backend: str, group: int, *,
                       gpus="0", head=None, layout=None, kv="f32"):
    """Two distinct prompts, unequal verify windows, then mixed MTP on/off in the same process."""
    cmd = [engine, "--serve", "--model", str(gguf), "--backend", backend, "--kv", kv,
           "--max-context", "64", "--drafting", "mtp", "--parallel", "2", "--batch-decode", str(group)]
    if backend != "cpu":
        cmd += ["--gpus", gpus]
    if head:
        cmd += ["--mtp", str(head)]
    prompts = {12: "1,2,3,4,5", 47: "4,1,6,9,3,2,7"}
    env = dict(os.environ, MAYA_NC_DRAFT_POLICY="0")
    if layout:
        env["MAYA_NC_TP_KV"] = layout
        if layout == "distributed":
            env.pop("MAYA_NC_TP", None)  # A decode group must not disable automatic TP.
        else:
            env["MAYA_NC_TP"] = "1"
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env) as proc:
        def read():
            line = proc.stdout.readline()
            assert line and not line.startswith("ERR"), line
            return line.split()

        def run(windows):
            tokens = {rid: [] for rid in windows}
            offered = {}
            lp = []
            dp = set()
            for rid, window in windows.items():
                extra = "logprobs=2 " if rid == 47 else ""
                if layout:
                    extra += "logit_bias=2:-inf "  # The TP fixture can emit EOS on the third step.
                print(f"GEN 12 rid={rid} cold=1 temperature=0 {extra}spec={window} spec_n_min={window - 1} "
                      f"spec_min_p=0 {prompts[rid]}", file=proc.stdin)
            proc.stdin.flush()
            while len(offered) < len(windows):
                parts = read()
                if parts[0] not in ("T", "LP", "DP", "DONE"):
                    continue
                rid = int(parts[1])
                assert rid in windows and rid not in offered
                if parts[0] == "T":
                    tokens[rid].append(int(parts[2]))
                elif parts[0] == "LP":
                    assert rid == 47 and np.isfinite(float(parts[3]))
                    lp.append(int(parts[2]))
                elif parts[0] == "DP":
                    dp.add(rid)
                    if group > 1 and len(windows) > 1 and min(windows.values()) > 1:
                        stats = dict(kv.split("=", 1) for kv in parts[2:])
                        assert int(stats["packed_mtp"]) > 0 and int(stats["packed_target"]) > 0, stats
                else:
                    assert int(parts[2]) == len(tokens[rid]) == 12, parts
                    offered[rid] = int(parts[8])
                    assert (offered[rid] > 0) == (windows[rid] > 1), parts
                    assert not offered[rid] or rid in dp
            assert lp == tokens.get(47, [])
            return tokens

        try:
            info = {}
            while True:
                fields = read()
                if fields[0] == "INFO":
                    info.update(x.split("=", 1) for x in fields[1:] if "=" in x)
                if fields[0] == "READY":
                    if layout:
                        assert info.get("tp_kv") == layout and info.get("batch_decode") == str(group), info
                    assert "multi=2" in fields
                    break
            ref = {rid: run({rid: 1})[rid] for rid in prompts}
            if layout:
                assert run({12: 1, 47: 1}) == ref
            assert run({12: 4, 47: 3}) == ref
            assert run({12: 1, 47: 4}) == ref
            if layout:
                assert run({47: 3})[47] == ref[47]
        finally:
            if proc.poll() is None:
                print("QUIT", file=proc.stdin, flush=True)
                proc.wait(timeout=30)
        assert proc.returncode == 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default=str(ROOT / "build" / "maya-nemochonk"))
    ap.add_argument("--mtp-test", default=str(pathlib.Path(ROOT / "build" / "nc_test_mtp")))
    a = ap.parse_args()
    with tempfile.TemporaryDirectory(prefix="nc-test-", ignore_cleanup_errors=True) as td:
        d = pathlib.Path(td)
        gguf, ckpt = d / "tiny.gguf", d / "ckpt"
        make_tiny_gguf.write_tiny_gguf(gguf, seed=0, write_checkpoint=ckpt, mtp=True)
        mref = R.NemoChonk(ckpt)
        ref = mref.forward([1, 2, 3, 4, 5]).astype(np.float32)[:, -1]
        backends = subprocess.check_output([a.engine, "--backends"], text=True).split()
        ok = True
        for backend in [b for b in ("cpu", "cuda", "hip", "sycl") if b in backends]:
            out = d / f"logits-{backend}.bin"
            cmd = [a.engine, "--model", str(gguf), "--ids", "1,2,3,4,5", "-n", "0", "--kv", "f32",
                   "--dump-logits", str(out), "--max-context", "64"]
            if backend in ("cuda", "hip", "sycl"):
                cmd += ["--backend", backend, "--gpus", "0"]
            env = dict(os.environ, MAYA_NC_FAST_LOAD="0")
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
            b = out.read_bytes()
            if backend == "cuda" and sys.platform.startswith("linux"):
                # The synthetic model uses the Nano binary. Force the Flash upload path
                # and require identical logits for direct reads and the mmap fallback.
                for direct in ("1", "0"):
                    env.update(MAYA_NC_FAST_LOAD="1", MAYA_NC_DIRECT_IO=direct)
                    out.unlink()
                    run = subprocess.run(cmd, check=True, capture_output=True, env=env)
                    assert b"parallel expert upload" in run.stderr, run.stderr
                    assert out.read_bytes() == b, f"expert upload changed logits (direct={direct})"
            nv, _ = struct.unpack("<II", b[:8])
            eng = np.frombuffer(b[8:], dtype="<f4").reshape(nv, -1)[:, -1]
            diff = float(np.max(np.abs(eng - ref)))
            same = int(eng.argmax()) == int(ref.argmax())
            print(f"{backend}: trunk argmax ref={ref.argmax()} engine={eng.argmax()} maxdiff={diff:.3e}")
            ok = ok and same and diff < 1e-3

        # Use a deliberately tight bound to make missing GDP clipping observable.
        bounded = d / "bounded.gguf"
        make_tiny_gguf.write_tiny_gguf(bounded, seed=0, write_checkpoint=d / "bounded",
                                       decay_min=-0.01, router_bias_space="logit")
        bounded_ref = R.NemoChonk(d / "bounded").forward([1, 2, 3, 4, 5]).astype(np.float32)[:, -1]
        for backend in [b for b in ("cpu", "cuda", "hip", "sycl") if b in backends]:
            out = d / f"bounded-{backend}.bin"
            cmd = [a.engine, "--model", str(bounded), "--ids", "1,2,3,4,5", "-n", "0", "--kv", "f32",
                   "--dump-logits", str(out), "--max-context", "64", "--backend", backend]
            if backend != "cpu":
                cmd += ["--gpus", "0"]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
            eng = np.fromfile(out, dtype="<f4", offset=8).reshape(len(bounded_ref), -1)[:, -1]
            np.testing.assert_allclose(eng, bounded_ref, atol=1e-3, rtol=0)
            print(f"{backend}: bounded GDP + logit router maxdiff={np.max(np.abs(eng - bounded_ref)):.3e}")

        # Sidecar MTP test (auto-discovery + explicit) + Python ref_nemochonk MTP logits parity
        trunk_gguf = d / "tiny-trunk.gguf"
        sidecar_gguf = d / "mtp-tiny-trunk.gguf"
        make_tiny_gguf.write_tiny_gguf(trunk_gguf, seed=0, mtp=True, mtp_sidecar=sidecar_gguf)
        if pathlib.Path(a.mtp_test).exists():
            mtp_dump = d / "mtp-row.bin"
            print("Running nc_test_mtp (inline)...")
            subprocess.run([a.mtp_test, str(gguf), "--dump-row", str(mtp_dump)], check=True)
            next_tok = int(ref.argmax())
            ref_mtp = mref.mtp_logits(mref.h_nextn, [2, 3, 4, 5, next_tok]).astype(np.float32)[:, -1]
            eng_mtp = np.frombuffer(mtp_dump.read_bytes(), dtype="<f4")
            mtp_diff = float(np.max(np.abs(eng_mtp - ref_mtp)))
            print(f"ref vs engine mtp_row argmax ref={ref_mtp.argmax()} engine={eng_mtp.argmax()} maxdiff={mtp_diff:.3e}")
            ok = ok and (int(ref_mtp.argmax()) == int(eng_mtp.argmax())) and (mtp_diff < 1e-3)
            print("Running nc_test_mtp (sidecar auto-discovery)...")
            subprocess.run([a.mtp_test, str(trunk_gguf)], check=True)
            print("Running nc_test_mtp (explicit --mtp)...")
            subprocess.run([a.mtp_test, str(trunk_gguf), str(sidecar_gguf)], check=True)

            # Flash uses post-attention FFN input for both routed and shared experts.
            flash_head = d / "flash-head.gguf"
            make_tiny_gguf.write_tiny_gguf(d / "flash-trunk.gguf", seed=0, mtp=True,
                                           mtp_sidecar=flash_head, mtp_shortcut=False)
            subprocess.run([a.mtp_test, str(trunk_gguf), str(flash_head), "--dump-row", str(mtp_dump)], check=True)
            mref.cfg.mtp.latent_moe_shortcut = False
            flash_ref = mref.mtp_logits(mref.h_nextn, [2, 3, 4, 5, next_tok]).astype(np.float32)[:, -1]
            flash_row = np.frombuffer(mtp_dump.read_bytes(), dtype="<f4")
            np.testing.assert_allclose(flash_row, flash_ref, atol=1e-3, rtol=0)
            print(f"Flash MTP without shortcut maxdiff={np.max(np.abs(flash_row - flash_ref)):.3e}")

        # Serve protocol test with MTP
        for backend in [b for b in ("cpu", "cuda", "hip", "sycl") if b in backends]:
            plain_toks, _ = run_serve_gen(a.engine, trunk_gguf, backend, sidecar_gguf, "off",
                                          "GEN 10 temperature=0 1,2,3,4,5")
            mtp_toks, dp = run_serve_gen(a.engine, trunk_gguf, backend, None, "mtp",
                                         "GEN 10 temperature=0 spec=4 spec_n_min=3 spec_min_p=0 1,2,3,4,5")
            print(f"{backend} serve: plain={plain_toks} mtp={mtp_toks} ({dp})")
            ok = ok and len(plain_toks) == 10 and (plain_toks == mtp_toks) and ("ds_offered=" in dp)

            check_parallel_mtp(a.engine, trunk_gguf, backend, 1)
            if backend == "cuda":
                check_parallel_mtp(a.engine, trunk_gguf, backend, 2)

        del mref
        gc.collect()
        return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
