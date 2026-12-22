"""Opt-in multi-GPU KV check. Run with the Nano test binary and two to six CUDA GPUs."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools' / 'nemochonk'))
import make_tiny_gguf as tiny
from test_engine import check_parallel_mtp


def fixture(model, head):
    build = tiny.S.make_params

    def geometry(**kwargs):
        kwargs.update(dim=64, hidden_dim=384, head_dim=256, n_heads=12, gdp_heads=12,
                      index_heads=8, index_dim=128, moe_intermediate=384, moe_latent=64, vocab_size=256)
        return build(**kwargs)

    with patch.object(tiny.S, 'make_params', geometry):
        tiny.write_tiny_gguf(model, seed=0, pattern='M-ME' + '*ME' * 12,
                             mtp=True, mtp_sidecar=head, mtp_shortcut=False)


def logits(engine, gpus, model, layout):
    # Compare a short prefix before rounding errors accumulate in the random fixture.
    out = model.with_suffix('.logits')
    cmd = [engine, '--model', model, '--ids', '3,4,5,6,7', '-n', '0', '--dump-logits', out,
           '--backend', 'cuda', '--gpus', gpus, '--max-context', '4096', '--kv', 'f16',
           '--prefill-chunk', '64']
    env = dict(os.environ, MAYA_NC_TP='1', MAYA_NC_TP_KV=layout, MAYA_NC_AR_F16='0')
    subprocess.run(cmd, check=True, env=env, stdout=subprocess.DEVNULL)
    values = np.fromfile(out, dtype='<f4', offset=8)
    assert values.size == 256 and np.isfinite(values).all()
    return values


def run(engine, gpus, model, head, kv, layout, mtp):
    cmd = [engine, '--serve', '--model', model, '--backend', 'cuda', '--gpus', gpus,
           '--max-context', '4096', '--kv', kv, '--prefill-chunk', '64',
           '--drafting', 'mtp' if mtp else 'off']
    if mtp:
        cmd.extend(['--mtp', head])
    env = dict(os.environ, MAYA_NC_TP='1', MAYA_NC_TP_KV=layout, MAYA_NC_SLOT_KEEP='0',
               MAYA_NC_DRAFT_POLICY='0')
    prompt = ','.join(str(3 + i % 47) for i in range(89))
    with tempfile.TemporaryFile(mode='w+') as log, subprocess.Popen(
            cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True) as p:
        def line():
            s = p.stdout.readline()
            if not s or s.startswith('ERR'):
                log.seek(0)
                raise RuntimeError(s + log.read())
            return s.split()

        def request(window, cold):
            print(f'GEN 24 temperature=0 logit_bias=2:-inf spec={window} spec_n_min={window - 1} '
                  f'spec_min_p=0 cold={cold} {prompt}', file=p.stdin, flush=True)
            out = []
            while True:
                fields = line()
                if fields[0] == 'T':
                    out.append(int(fields[1]))
                if fields[0] == 'DONE':
                    assert len(out) == 24 and int(fields[1]) == 24, fields
                    assert (int(fields[7]) > 0) == (window > 1), fields
                    return out

        try:
            cap = total = 0
            while True:
                fields = line()
                if fields[0] == 'READY':
                    break
                values = dict(x.split('=', 1) for x in fields[1:] if '=' in x)
                if fields[0] == 'VRAM':
                    total += int(values['kv'])
                if fields[0] == 'INFO' and 'kv_cap' in values:
                    cap = float(values['kv_cap'])
                    assert values.get('tp_kv') == layout, values
            assert cap > 0 and abs(total / 2**20 - cap) < 0.01, (cap, total)
            ref = request(1, 1)
            if mtp:
                assert request(4, 1) == ref
                assert request(4, 0) == ref
        finally:
            if p.poll() is None:
                print('QUIT', file=p.stdin, flush=True)
                p.wait(timeout=30)
        log.seek(0)
        text = log.read()
        assert p.returncode == 0 and 'tensor-parallel' in text, text
        assert ('KV distributed' in text) == (layout == 'distributed')
        return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', default=str(ROOT / 'build' / 'maya-nemochonk'))
    parser.add_argument('--gpus', default='0,1')
    a = parser.parse_args()
    count = len(a.gpus.split(','))
    with tempfile.TemporaryDirectory() as td:
        model, head = Path(td) / 'tiny.gguf', Path(td) / 'draft.gguf'
        fixture(model, head)
        for layout, kv in [('replicated', 'f16'), ('distributed', 'q8')]:
            check_parallel_mtp(a.engine, model, 'cuda', 2, gpus=a.gpus, head=head, layout=layout, kv=kv)
            print('packed TP', layout, kv, 'OK', flush=True)
        before = logits(a.engine, a.gpus, model, 'replicated')
        after = logits(a.engine, a.gpus, model, 'distributed')
        cosine = before @ after / (np.linalg.norm(before) * np.linalg.norm(after))
        assert cosine > 0.999 and before.argmax() == after.argmax(), cosine
        print('logit cosine', cosine, flush=True)
        for kv, mtp in [('f16', True), ('q8', True), ('f16', False)]:
            old = run(a.engine, a.gpus, model, head, kv, 'replicated', mtp)
            new = run(a.engine, a.gpus, model, head, kv, 'distributed', mtp)
            row = 640 * (2 if kv == 'f16' else 34 / 32)
            assert old - new == (count - 1) * (12 + int(mtp)) * 4096 * row, (old, new)
            print(kv, mtp, 'saved bytes', old - new, flush=True)


if __name__ == '__main__':
    main()
