"""Compare the Glimmer projector and the optional mtmd reference on identical pixel inputs."""
import argparse
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np


def compare(engine, reference, model, projector, folder):
    media = folder / "test.gvi"
    rng = np.random.default_rng(42)
    shapes = [(224, 336, 1), (560, 140, 1), (896, 896, 1), (336, 224, 2)]
    ids = [200000]
    with media.open("wb") as stream:
        stream.write(struct.pack("<4sI", b"GVI1", len(shapes)))
        for w, h, frames in shapes:
            ids.append(200080 if frames == 1 else 200082)
            stream.write(struct.pack("<4i", len(ids), w, h, frames))
            stream.write(rng.bytes(w * h * 3 * frames))
            ids.extend([200092] * (w * h // (28 * frames)**2))
            ids.append(200081 if frames == 1 else 200083)
    expected, actual = folder / "ref.f32", folder / "test.f32"
    subprocess.run([reference, model, projector, media, expected], check=True)
    res = subprocess.run([engine, "--serve", "--model", model, "--mmproj", projector,
                          "--dump-vision", actual], check=True, text=True, cwd=folder,
                         input=f"GENI 1 temperature=0 test.gvi {','.join(map(str, ids))}\n",
                         stdout=subprocess.PIPE)
    assert "DONE " in res.stdout and "ERR " not in res.stdout, res.stdout
    a, b = [np.fromfile(path, np.float32).reshape(-1, 6656) for path in (expected, actual)]
    assert a.shape == b.shape == (ids.count(200092), 6656)
    assert np.isfinite(b).all()
    print("Embeddings", b.shape, "max error", np.max(np.abs(a - b)))
    np.testing.assert_allclose(a, b, atol=1e-4, rtol=1e-5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("engine", "reference", "model", "projector"):
        parser.add_argument(key, type=lambda s: Path(s).absolute())
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        compare(args.engine, args.reference, args.model, args.projector, Path(work))
