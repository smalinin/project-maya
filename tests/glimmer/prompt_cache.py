"""Check Glimmer KV reuse across turns against cold prefill, including images and DFlash."""
import argparse
from pathlib import Path
import struct
import subprocess
import tempfile


def compare(engine, model, projector, ids, extra, work):
    seed = ids.read_text().split()
    prefix = (seed * (1 + 3100 // len(seed)))[:3010] + ["200080"]
    prompt = prefix + ["200092"] * 4 + ["200081"] + seed[:32]
    image = (len(prefix), 17)
    trace = work / "logits.bin"
    proc = subprocess.Popen([engine, "--model", model, "--mmproj", projector, "--serve",
                             "--max-context", "8192", "--dump-logits", trace, *extra],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    serial = 0

    def send(line):
        print(line, file=proc.stdin, flush=True)

    def recv():
        line = proc.stdout.readline()
        if not line or line.startswith("ERR"):
            raise RuntimeError(line or f"engine exited ({proc.poll()})")
        return line.split()

    def reset():
        send("RESET")
        assert recv() == ["OK"]

    def run(tokens, images, turn, steps=8):
        nonlocal serial
        serial += 1
        path = work / f"{serial}.gvi"
        if images:
            with path.open("wb") as stream:
                stream.write(struct.pack("<4sI", b"GVI1", len(images)))
                for pos, color in images:
                    stream.write(struct.pack("<4i", pos, 56, 56, 1))
                    stream.write(bytes([color]) * (56 * 56 * 3))
        cmd = "GENI" if images else "GEN"
        media = f" {path}" if images else ""
        send(f"{cmd} {steps} temperature=0 turn={turn}{media} " + ",".join(tokens))
        out = []
        while True:
            row = recv()
            if row[0] == "T":
                out.append(row[1])
            if row[0] == "DONE":
                assert out and len(out) == int(row[1])
                with trace.open("rb") as f:
                    f.seek(-202048 * 4, 2)
                    logits = f.read()
                return int(row[8]), out, logits

    def check(tokens, images, expected):
        reused, out, logits = run(tokens, images, "independent")
        assert reused == expected, (reused, expected)
        reset()
        cold, ref, raw = run(tokens, images, "cold")
        assert cold == 0 and out == ref and logits == raw, (reused, out, ref)
        print(f"reuse {reused}/{len(tokens)}, cold logits and greedy tokens match", flush=True)

    try:
        while recv()[0] != "READY":
            pass
        _, out, _ = run(prompt, [image], "a")
        check(prompt, [image], len(prompt))
        # Same shape and token IDs, different RGB. The replacement must run the projector.
        changed = (len(prefix), 200)
        check(prompt, [changed], 2560)
        extended = prompt + ["200080"] + ["200092"] * 4 + ["200081", "31"]
        both = [changed, (len(prompt) + 1, 72)]
        check(extended, both, len(prefix) + 4)
        # Keep the second image but edit the suffix. A visual span is never split.
        check(extended + ["12"], both, len(prompt) + 5)
        reset()
        _, out, _ = run(prompt, [image], "same")
        # A long internal continuation rolls the SWA and DFlash windows beyond
        # the initial prompt. The next independent turn must restore both.
        continuation = prompt + out[:-1] + ["24"] * 1200
        reused, _, _ = run(continuation, [image], "same")
        assert reused == len(prompt) + len(out) - 1
        check(prompt + ["45"], [image], len(prefix) + 4)
        # Text-only turns must not inherit visual embeddings for matching IDs.
        check(prompt + ["45"], [], 2560)
    finally:
        if proc.poll() is None:
            send("QUIT")
        proc.wait(timeout=45)
    assert proc.returncode == 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("engine", "model", "projector", "ids"):
        parser.add_argument(key, type=Path)
    args, flags = parser.parse_known_args()
    with tempfile.TemporaryDirectory() as work:
        compare(args.engine, args.model, args.projector, args.ids, flags, Path(work))
