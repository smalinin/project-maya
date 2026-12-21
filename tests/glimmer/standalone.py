"""Check the Linux deployment from an empty directory with no loader overrides."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


def check(executable, model=None):
    env = {"PATH": os.defpath, "LC_ALL": "C"}
    with tempfile.TemporaryDirectory() as work:
        binary = shutil.copy2(executable, Path(work) / "maya-glimmer")
        dynamic = subprocess.check_output(["readelf", "-d", binary], text=True, cwd=work, env=env)
        for line in dynamic.splitlines():
            if re.search(r"\((?:NEEDED|RUNPATH|RPATH)\)", line):
                print(line.strip())
                if re.search(r"ggml|llama|b13494", line, re.I):
                    raise RuntimeError(f"Unexpected external dependency: {line}")
        subprocess.run([binary, "--help"], cwd=work, env=env, check=True, stdout=subprocess.DEVNULL)
        if model:
            subprocess.run([binary, "--check", "--model", model.absolute()], cwd=work, env=env, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    check(args.executable, args.model)
