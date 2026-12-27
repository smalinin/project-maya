"""Opt-in CUDA regression for NemoChonk sparse prefill on two TP ranks."""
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


def fixture(path, heads):
    build = tiny.S.make_params

    def geometry(**kwargs):
        kwargs.update(dim=64, hidden_dim=384, head_dim=256, n_heads=heads,
                      gdp_heads=8, index_heads=heads // 4, index_dim=128,
                      index_topk=128, moe_intermediate=384, moe_latent=64, vocab_size=256)
        return build(**kwargs)

    with patch.object(tiny.S, 'make_params', geometry):
        tiny.write_tiny_gguf(path, seed=2, pattern='M-ME*M')


def logits(args, path, kv, mqa, indexer, split, fused=0):
    out = path.with_suffix('.logits')
    # Cross top-k, start a second chunk and leave a non-tiled tail.
    ids = ','.join(str((i * 13 + i // 7) % 247 + 3) for i in range(1041))
    cmd = [args.engine, '--repeatable', '--model', path, '--ids', ids, '-n', '0', '--dump-logits', out,
           '--backend', 'cuda', '--gpus', args.gpus, '--max-context', '4096',
           '--kv', kv, '--prefill-chunk', '512']
    env = dict(os.environ, MAYA_NC_TP='1', MAYA_NC_AR_F16='1', MAYA_NC_TP_KV='distributed',
               MAYA_NC_MQA_Q8_H32=str(mqa), MAYA_NC_INDEXER_H8=str(indexer),
               MAYA_NC_TP_PREFILL_ATTN=str(split), MAYA_NC_IDX_FAST=str(fused))
    result = subprocess.run(cmd, check=True, env=env, stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE, text=True, timeout=90)
    assert 'KV distributed' in result.stderr, result.stderr
    if split:
        assert 'sparse prefill assist' in result.stderr, result.stderr
    values = np.fromfile(out, dtype='<f4', offset=8)
    assert values.size == 256 and np.isfinite(values).all()
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', default=str(ROOT / 'build' / 'maya-nemochonk'))
    parser.add_argument('--gpus', default='0,1')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as td:
        model = Path(td) / 'tiny.gguf'
        for heads in (32, 16):
            fixture(model, heads)
            for kv in ('q8', 'f16'):
                ref = logits(args, model, kv, 0, 0, 0)
                for mqa, indexer in ([(1, 0), (0, 1), (1, 1)] if heads == 32 else [(1, 1)]):
                    fast = logits(args, model, kv, mqa, indexer, 0)
                    cosine = ref @ fast / (np.linalg.norm(ref) * np.linalg.norm(fast))
                    print(heads, kv, mqa, indexer, 'cosine', cosine, flush=True)
                    assert cosine > 0.999
                if heads == 16 and kv == "f16":
                    # Nano: four index heads. Cross top-k and a tail shorter than a warp.
                    np.testing.assert_array_equal(fast, logits(args, model, kv, 1, 1, 0, fused=1))
                split = logits(args, model, kv, 1, 1, 1)
                np.testing.assert_array_equal(fast, split)


if __name__ == '__main__':
    main()
