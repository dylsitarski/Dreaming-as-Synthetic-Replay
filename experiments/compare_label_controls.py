"""Separate image mixing from label softness in the label-noise inverted U.

With 20% wrong training labels, patch-recombination dreams follow an inverted U over strength.
Recombination strength sets both how much of the image is replaced and how soft its label is.
Two controls keep the images unchanged and change only the label:
  label only   the exact soft labels of the recombination dream (same random draw)
  smoothing    label smoothing as soft, on average, as a recombination label of that strength

Prints, for every strength, each arm's mean paired change in test accuracy against the wake model,
then the paired gap recombination - control. p is the exact two-sided sign-flip test over 8 seeds.
Strength 0 is the same clean continuation in every arm (taken from the recombination sweep).

    python experiments/compare_label_controls.py
"""

import json
from pathlib import Path

import numpy as np

from compare_label_noise import WAKE, sign_flip_p

R = Path(__file__).resolve().parents[1] / "results"
SEEDS = list(range(8))
STRENGTHS = [0.0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0]
ARMS = {  # label: results folder
    "recombination": "dream_fmnist_noisy20_recombine_strength",
    "label only": "dream_fmnist_noisy20_recombine_label_only",
    "smoothing": "dream_fmnist_noisy20_recombine_smooth",
}


def test_acc(folder: str, strength: float) -> np.ndarray:
    if strength == 0:  # identical in every arm
        folder = ARMS["recombination"]
    runs = [R / folder / f"strength={strength}" / f"seed{s}" / "summary.json" for s in SEEDS]
    return np.array([json.load(open(f))["final"]["test_acc"] for f in runs]) * 100


def main() -> None:
    wake = np.array([json.load(open(R / WAKE / f"seed{s}" / "summary.json"))["final"]["test_acc"] for s in SEEDS]) * 100
    acc = {(a, s): test_acc(f, s) for a, f in ARMS.items() for s in STRENGTHS}

    print(f"Wake model: {wake.mean():.2f}% test accuracy (8 seeds)\n")
    print("Change against the wake model (points), mean over 8 seeds")
    print("strength " + "".join(a.rjust(16) for a in ARMS))
    for s in STRENGTHS:
        print(f"{s:>8} " + "".join(f"{(acc[a, s] - wake).mean():+16.2f}" for a in ARMS))

    print("\nRecombination - control (points; seeds where recombination is higher; p)")
    print("strength " + "".join(f"vs {a}".rjust(26) for a in list(ARMS)[1:]))
    for s in STRENGTHS[1:]:
        cells = []
        for a in list(ARMS)[1:]:
            d = acc["recombination", s] - acc[a, s]
            cells.append(f"{d.mean():+.2f} ({(d > 0).sum()}/8, p {sign_flip_p(d):.3f})".rjust(26))
        print(f"{s:>8} " + "".join(cells))

    print("\nShape of each curve: peak strength, peak - strength 1.0 (seeds, p)")
    for a in ARMS:
        means = [(acc[a, s] - wake).mean() for s in STRENGTHS]
        peak = STRENGTHS[int(np.argmax(means))]
        d = acc[a, peak] - acc[a, 1.0]
        print(f"  {a:14} peak at {peak}: {max(means):+.2f}; peak - 1.0 = {d.mean():+.2f} "
              f"({(d > 0).sum()}/8, p {sign_flip_p(d):.3f})")


if __name__ == "__main__":
    main()
