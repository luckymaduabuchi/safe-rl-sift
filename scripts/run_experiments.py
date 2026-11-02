"""Launch the method x seed grid in parallel (one process per run, matched budgets).

Example (pilot, Section 5):
    python -m scripts.run_experiments --methods sac sac_lag fixed adaptive --seeds 0 1 2
Extra args after `--` are forwarded to safenav.train, e.g. `-- --steps 100000`.
"""
import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from safenav.train import METHODS


def main():
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="runs/pilot")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--live", action="store_true",
                    help="open one final-policy episode after each run; requires --workers 1")
    args = ap.parse_args(argv)
    if args.live:
        if args.workers != 1:
            ap.error("--live requires --workers 1 so GUI windows are not opened by parallel workers")
        extra.append("--live")

    def run(job):
        method, seed = job
        log_dir = os.path.join(args.out, method, f"seed{seed}")
        os.makedirs(log_dir, exist_ok=True)
        cmd = [sys.executable, "-m", "safenav.train", "--method", method, "--seed", str(seed),
               "--out", args.out] + extra
        with open(os.path.join(log_dir, "stdout.log"), "w") as f:
            rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
        print(f"{'done' if rc == 0 else f'FAILED rc={rc}'}: {method} seed {seed}", flush=True)
        return rc

    jobs = [(m, s) for s in args.seeds for m in args.methods]
    with ThreadPoolExecutor(args.workers) as ex:
        rcs = list(ex.map(run, jobs))
    sys.exit(int(any(rcs)))


if __name__ == "__main__":
    main()
