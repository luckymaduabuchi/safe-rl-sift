"""Record machine, package, and frozen-manifest metadata beside a result batch."""
import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", required=True)
    args = ap.parse_args()
    packages = {}
    for name in ("torch", "numpy", "gymnasium", "safety-gymnasium", "mujoco", "omnisafe"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, check=False, timeout=10).stdout.strip() or None
    except (FileNotFoundError, subprocess.TimeoutExpired):
        gpu = None
    out = dict(created_utc=datetime.now(timezone.utc).isoformat(), python=sys.version, platform=platform.platform(),
               cpu=platform.processor(), packages=packages, gpu=gpu,
               manifest_sha256=__import__("hashlib").sha256(Path(args.manifest).read_bytes()).hexdigest(),
               manifest_path=str(Path(args.manifest).resolve()))
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
