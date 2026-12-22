"""Integration test for the native Glimmer multi-request protocol on CUDA."""
import argparse
from pathlib import Path
import subprocess


def compare(engine, model, ids, count, extra):
    p = subprocess.Popen([engine, "--model", model, "--serve", "--parallel", str(count), *extra],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    seed = ids.read_text().split()
    assert len(seed) > 2
    prompts = [(seed * (1 + 3100 // len(seed)))[:3010] + [str(22+i)] for i in range(count)]

    def send(line):
        print(line, file=p.stdin, flush=True)

    live_drafts = []

    def recv():
        line = p.stdout.readline()
        while line.startswith("STAT "):
            metrics = dict(x.split("=") for x in line.split()[1:])
            live_drafts.append(metrics)
            assert 0 < int(metrics["draft_active"]) <= count
            assert 0 <= int(metrics["draft_acc"]) <= int(metrics["draft_off"])
            line = p.stdout.readline()
        if not line:
            raise RuntimeError(f"engine exited ({p.poll()})")
        return line.split()

    def reset():
        send("RESET")
        assert recv() == ["OK"]

    def submit(rid, prompt, slot=None, n=48, turn=None):
        key = "" if slot is None else f" slot={slot}"
        if turn is not None:
            key += f" turn={turn}"
        send(f"GEN {n} temperature=0 rid={rid}{key} " + ",".join(prompt))

    def collect(rids, cancel=None, concurrent=False):
        tokens = {rid: [] for rid in rids}
        stats, errors = {}, []
        while len(stats) < len(tokens):
            tag, raw, *values = recv()
            rid = int(raw)
            assert rid in tokens and rid not in stats, (tag, rid)
            if tag == "T":
                tokens[rid].append(int(values[0]))
                if rid == cancel and len(tokens[rid]) == 1:
                    send(f"STOP {rid}")
            elif tag == "DONE":
                if concurrent and not stats:
                    assert sum(bool(t) for t in tokens.values()) >= 2, "no token overlap"
                assert int(values[0]) == len(tokens[rid])
                stats[rid] = values
            elif tag == "ERR":
                errors.append(rid)
            else:
                assert tag == "PP"
        return tokens, stats, errors

    try:
        cards, info = [], {}
        while (line := recv())[0] != "READY":
            print(*line, flush=True)
            if line[0] == "VRAM":
                cards.append(dict(x.split("=") for x in line[1:]))
            if line[0] == "INFO":
                info.update(x.split("=") for x in line[1:])
        assert f"multi={count}" in line and "stop" in line
        width = (int(line[1]) + 255) // 256 * 256
        ring = min(width, int(info["swa_ring"]) or width)
        covered = []
        for card in cards:
            lo, hi = map(int, card["layers"].split("-"))
            layers = range(lo, hi + 1)
            covered.extend(layers)
            # Glimmer has three sliding layers then one global layer.
            sw = sum(i % 4 != 3 for i in layers)
            rows = sw * ring + (len(layers) - sw) * width
            assert int(card["kv"]) == rows * 1024 * count
            scratch = min(width, int(info["swa_scratch"]))
            assert int(card["prompt"]) == (scratch * 1024 * count if sw and ring < width else 0)
        assert covered == list(range(52))
        # Compare concurrent answers with isolated cold decodes in the very same process.
        reference = {}
        for i in range(min(count, 2)):
            reset()
            submit(i, prompts[i], 0)
            reference[i] = collect([i])[0][i]
            assert reference[i]
        reset()
        for i in range(count):
            submit(i, prompts[i], i)
        answers, stats, errors = collect(range(count), concurrent=True)
        assert not errors and all(answers.values())
        assert all(answers[i] == reference[i] for i in reference)
        assert all(int(s[7]) == 0 for s in stats.values())
        if int(info["dflash"]):
            assert any(int(sample["draft_rounds"]) for sample in live_drafts)
        else:
            assert not live_drafts
        print("simultaneous cold decodes OK", count, flush=True)
        # Auto placement should find the matching slot even in reverse order.
        for i in reversed(range(count)):
            submit(i, prompts[i])
        repeated, stats, errors = collect(range(count))
        assert not errors and answers == repeated
        assert all(int(stats[i][7]) == len(prompts[i]) for i in range(count))
        # Pin the next request to a busy slot, cancel only its predecessor.
        submit(101, prompts[0], 0, 1024)
        submit(102, prompts[1], 1)
        submit(103, prompts[0], 0)
        data, stats, errors = collect([101, 102, 103], cancel=101)
        assert not errors and stats[101][4] == "cancel" and 0 < len(data[101]) < 1024
        assert data[102] == reference[1] and data[103] == reference[0]
        submit(104, seed, count)
        submit(105, prompts[1], 1)
        data, _, errors = collect([104, 105])
        assert errors == [104] and data[105] == reference[1]
        # Global STOP also cancels a request waiting on a pinned slot.
        submit(106, prompts[0], 0, 1024)
        submit(107, prompts[1], 1, 1024)
        submit(108, prompts[0], 0, 1024)
        send("STOP")
        data, stats, errors = collect([106, 107, 108])
        assert not errors and all(row[4] == "cancel" for row in stats.values()) and not data[108]
        print("reuse, queue, targeted/global STOP, invalid slot and isolation OK", flush=True)
        # A guard continuation includes all generated tokens except the last
        # (the stop token or unprocessed anchor), followed by a server suffix.
        reset()
        submit(110, prompts[0], 0, turn="a")
        out, _, errors = collect([110])
        assert not errors and len(out[110]) > 1
        prompt = prompts[0] + list(map(str, out[110][:-1])) + seed[:3]
        for rid in (111, 112):
            submit(rid, prompt, turn="a")
            out, stats, errors = collect([rid])
            assert not errors and int(stats[rid][7]) == len(prompt) - 3, stats
            prompt = prompt + list(map(str, out[rid][:-1])) + seed[:3]
        submit(113, prompt, 0, turn="b")
        out, stats, errors = collect([113])
        # A new request may reuse the original prompt's whole chunks, but
        # never the preceding turn's decode rows or internal guard suffixes.
        chunk = int(info["chunk"])
        assert not errors and int(stats[113][7]) == len(prompts[0]) // chunk * chunk, stats
        changed = prompt + list(map(str, out[113][:-1])) + seed[:3]
        changed[len(prompt)] = str((int(changed[len(prompt)]) + 1) % 1000)
        submit(114, changed, 0, turn="b")
        _, stats, errors = collect([114])
        assert not errors and int(stats[114][7]) <= len(prompt), stats
        print("committed decode reuse, turn isolation and changed suffix OK", flush=True)
    finally:
        if p.poll() is None:
            send("QUIT")
        p.wait(timeout=45)
    assert p.returncode == 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("engine", "model", "ids"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--parallel", type=int, choices=range(2, 9), default=2)
    args, flags = parser.parse_known_args()
    compare(args.engine, args.model, args.ids, args.parallel, flags)
