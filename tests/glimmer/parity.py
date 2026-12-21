"""Compare the text engine to the saved b13494 vectors, without an HTTP server."""
import argparse
from pathlib import Path
import re
import subprocess

import numpy as np


def logprob(x):
    x = x.astype(np.float64) - x.max()
    return x - np.log(np.exp(x).sum())


def compare(exe, model, ref, folder, gpus, split):
    ids = Path(str(ref) + ".ids").read_text().split()
    cases = Path(str(ref) + ".txt").read_text().splitlines()[1:]
    context = max(8192, max(int(s.split()[0]) for s in cases) + 512)
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / (ref.name + ".f32")
    proc = subprocess.Popen([exe, "--serve", "--model", model, "--gpus", gpus, "--layer-split", split,
                             "--max-context", str(context), "--dump-logits", output],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def line():
        s = proc.stdout.readline().strip()
        if not s or s.startswith("ERR"):
            raise RuntimeError(s or "engine stopped")
        return s

    def send(s):
        print(s, file=proc.stdin, flush=True)

    def reset():
        send("RESET")
        assert line() == "OK"

    def run(prompt, steps, sampling="temperature=0", cancel=False):
        send(f"GEN {steps} {sampling} " + ",".join(prompt))
        words = []
        while True:
            s = line()
            if s.startswith("T "):
                words.append(int(s.split()[1]))
                if cancel and len(words) == 1:
                    send("STOP")
            if s.startswith("DONE "):
                return words, s.split()

    try:
        while not (s := line()).startswith("READY "):
            print(s, flush=True)
        for row in cases:
            n = int(row.split()[0])
            want = [int(x) for x in re.search(r"greedy=([0-9,]+)", row)[1].strip(",").split(",")]
            prompt = (ids * (1 + n // len(ids)))[:n]
            reset()
            tokens, stats = run(prompt, len(want))
            a = np.fromfile(f"{ref}.{n}.f32", np.float32)
            with output.open("rb") as stream:
                stream.seek(-a.nbytes, 2)
                b = np.fromfile(stream, np.float32)
            err = np.abs(a - b)
            la, lb = map(logprob, (a, b))
            kl = np.dot(np.exp(la), la - lb)
            top10 = len(set(a.argsort()[-10:]) & set(b.argsort()[-10:]))
            print(n, "kl", kl, "top10", top10, "max", err.max(), "rms", np.mean(err**2)**.5,
                  "same", tokens == want, "top1", a.argmax(), b.argmax(), "pp_ms", stats[3],
                  "tg", round(1000 * (len(tokens)-1) / float(stats[4]), 2), flush=True)
            assert np.isfinite(b).all() and tokens == want
            assert err.max() < .001 and abs(kl) < 1e-7
            if n > 2048:
                again, stats = run(prompt, len(want))
                print("reused", stats[8], flush=True)
                assert again == tokens and int(stats[8]) == n - 1
        reset()
        tokens, stats = run(ids, 128, cancel=True)
        assert 0 < len(tokens) < 128 and stats[5] == "cancel"
        reset()
        sampled = run(ids, 20, "temperature=1 seed=2026")[0]
        reset()
        assert sampled == run(ids, 20, "temperature=1 seed=2026")[0]
        print("STOP and seed OK", flush=True)
    finally:
        if proc.poll() is None:
            send("QUIT")
        proc.wait(timeout=30)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("exe", "model", "reference", "output"):
        ap.add_argument(arg, type=Path)
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--split", default="auto")
    a = ap.parse_args()
    compare(a.exe, a.model, a.reference, a.output, a.gpus, a.split)
