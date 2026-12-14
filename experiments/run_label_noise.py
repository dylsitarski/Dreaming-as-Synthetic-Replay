"""Run the whole label-noise study (20% wrong training labels), in parallel lanes of seeds.

Each lane trains the noisy wake models for its seeds, then the four dream phases on them, then the
three 80-epoch controls. Every run uses OMP_NUM_THREADS=3 (results move by a few tenths of a point
with the thread count), and all compared runs must come from one computer.

    python experiments/run_label_noise.py --check          # seed 0 wake only (~6 min): does test accuracy fall?
    python experiments/run_label_noise.py                  # everything: 8 seeds in 3 lanes
    python experiments/run_label_noise.py --lanes 4 --seeds 0 1 2 3 4 5 6 7
    python experiments/compare_label_noise.py              # results table

Logs go to logs/label_noise_<lane>.log (git-ignored). A lane stops at its first failed run.
"""

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WAKE = "configs/baseline_fmnist_noisy20.yaml"
DREAMS = [f"configs/dream_fmnist_noisy20_{t}.yaml" for t in ("continue", "recombine", "elastic", "cutmix_box")]
CONTROLS = [
    f"configs/baseline_fmnist_noisy20_{t}.yaml"
    for t in ("plain80", "cutmix_then_clean", "elastic_then_clean")
]


def jobs() -> list[tuple[str, str]]:
    return [("run_baseline.py", WAKE)] + [("run_dream.py", c) for c in DREAMS] + [
        ("run_baseline.py", c) for c in CONTROLS
    ]


def lane(name: str, seeds: list[int], steps: list[tuple[str, str]]) -> bool:
    env = {**os.environ, "OMP_NUM_THREADS": "3", "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    log_path = ROOT / "logs" / f"label_noise_{name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as log:
        for script, config in steps:
            cmd = [sys.executable, f"experiments/{script}", "--config", config, "--seeds", *map(str, seeds)]
            log.write(f"$ {' '.join(cmd)}\n")
            log.flush()
            print(f"[lane {name}] {config} seeds {seeds}", flush=True)
            if subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode:
                print(f"[lane {name}] FAILED on {config}; see {log_path}", flush=True)
                return False
    print(f"[lane {name}] done", flush=True)
    return True


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    p.add_argument("--lanes", type=int, default=3)
    p.add_argument("--check", action="store_true", help="train only the seed-0 wake model")
    args = p.parse_args()

    if args.check:
        ok = lane("check", [0], [("run_baseline.py", WAKE)])
        print("Now run: python experiments/compare_label_noise.py --check")
        sys.exit(0 if ok else 1)

    n = min(args.lanes, len(args.seeds))
    chunks = [args.seeds[i::n] for i in range(n)]
    with ThreadPoolExecutor(n) as pool:
        results = list(pool.map(lambda i: lane("abcdefgh"[i], chunks[i], jobs()), range(n)))
    if not all(results):
        sys.exit(1)
    print("All runs finished. Now run: python experiments/compare_label_noise.py")


if __name__ == "__main__":
    main()
