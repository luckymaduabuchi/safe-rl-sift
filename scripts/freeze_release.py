"""Create an immutable, self-describing source snapshot for a reported experiment batch.

The repository is intentionally usable without Git.  This tool therefore records SHA-256 hashes for
every source file as well as the Python package versions, rather than relying on a commit identifier.

Example:
    python -m scripts.freeze_release --tag neurips_20261024
"""
import argparse
import hashlib
import json
import platform
import shutil
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("safenav", "scripts", "tests", "paper", "docs", "environment.yml", "pytest.ini", "README.md")
SKIP_PARTS = {"__pycache__", ".pytest_cache", ".aux", ".bbl", ".blg", ".log", ".out", ".pdf"}


def keep(path: Path) -> bool:
    return not any(part in SKIP_PARTS for part in path.parts)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def copy_source(src: Path, dst: Path) -> None:
    if src.is_dir():
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", "*.aux", "*.bbl", "*.blg", "*.log", "*.out", "*.pdf"))
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def manifest(snapshot: Path) -> dict:
    files = {}
    for path in sorted(snapshot.rglob("*")):
        if path.is_file() and keep(path.relative_to(snapshot)):
            files[str(path.relative_to(snapshot))] = sha256(path)
    packages = {}
    for name in ("gymnasium", "matplotlib", "mujoco", "numpy", "omnisafe", "pandas", "pytest",
                 "safety-gymnasium", "scipy", "torch"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "packages": packages,
        "source_sha256": files,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="directory name under runs/; use a stable release label")
    ap.add_argument("--force", action="store_true", help="replace an incomplete snapshot directory")
    args = ap.parse_args()
    target = ROOT / "runs" / args.tag
    snapshot = target / "code_snapshot"
    if target.exists():
        if not args.force:
            raise SystemExit(f"{target} exists; choose a new --tag or pass --force for an incomplete snapshot")
        shutil.rmtree(target)
    snapshot.mkdir(parents=True)
    for relative in SOURCES:
        src = ROOT / relative
        if src.exists():
            copy_source(src, snapshot / relative)
    data = manifest(snapshot)
    (target / "MANIFEST.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    (target / "REPRODUCE.md").write_text(
        "# Reproduction snapshot\n\n"
        "Use the `safenav` Conda environment described by `code_snapshot/environment.yml`.\n\n"
        "The manifest hashes every included source file.  Run experiments from this directory, for example:\n\n"
        "```bash\n"
        "cd runs/" + args.tag + "/code_snapshot\n"
        "python -m scripts.shield_calibration --out ../../results/e1_" + args.tag + "\n"
        "```\n"
    )
    print(target)


if __name__ == "__main__":
    main()
