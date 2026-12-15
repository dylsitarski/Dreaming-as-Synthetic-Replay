"""Plot final test accuracy and test loss against a swept value, mean +/- std over seeds.

Usage:
    python experiments/plot_sweep.py results/dream_fmnist_noise

Each run folder is named <key>=<value> (as written by a config `sweep`). For dream runs, a dashed
line marks the wake-phase final metrics read from summary.json, so a point above it (accuracy) or
below it (loss) means the dream helped. Saves sweep.png in the experiment folder.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("exp_dir", type=Path)
    args = p.parse_args()
    exp = args.exp_dir

    runs = sorted(
        {f.parent.parent for f in exp.glob("*/seed*/summary.json")},
        key=lambda r: float(r.name.partition("=")[2]),
    )
    if not runs:
        raise SystemExit(f"No <key>=<value>/seed*/summary.json under {exp}")
    key = runs[0].name.partition("=")[0]
    xs = [float(r.name.partition("=")[2]) for r in runs]
    summaries = [
        [json.loads(f.read_text()) for f in sorted(r.glob("seed*/summary.json"))] for r in runs
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric, scale, label in [
        (axes[0], "test_acc", 100, "test accuracy (%)"),
        (axes[1], "test_loss", 1, "test loss"),
    ]:
        vals = np.array([[scale * s["final"][metric] for s in ss] for ss in summaries])
        ax.errorbar(xs, vals.mean(1), yerr=vals.std(1), marker="o", capsize=3, label="after dream")
        if "wake_final" in summaries[0][0]:
            wake = [scale * s["wake_final"][metric] for ss in summaries for s in ss]
            ax.axhline(np.mean(wake), color="gray", ls="--", label="wake phase (before dream)")
        ax.set_xlabel(key)
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.suptitle(f"{exp.name} ({len(summaries[0])} seeds, mean ± std)")
    fig.tight_layout()
    out = exp / "sweep.png"
    fig.savefig(out, dpi=120)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
