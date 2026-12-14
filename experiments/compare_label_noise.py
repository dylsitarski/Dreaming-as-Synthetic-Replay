"""Summarize the label-noise study (run it after experiments/run_label_noise.py).

Prints, for 20% wrong training labels:
  1. the wake models' test accuracy over training: does it fall, and what does early stopping give?
  2. every arm's final test accuracy, with paired changes against the wake model, the clean
     continuation (wake + 20 clean epochs) and 80 plain epochs; p is the exact two-sided sign-flip
     test over the seeds;
  3. memorization: of the training images whose label was changed, the percentage the final model
     predicts with the wrong (given) label and with the true label.

    python experiments/compare_label_noise.py           # all 8 seeds
    python experiments/compare_label_noise.py --check   # seed-0 wake curve only
"""

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from dreamreplay.data import load_splits
from dreamreplay.models import build_model
from dreamreplay.utils import load_config

R = Path(__file__).resolve().parents[1] / "results"
WAKE = "baseline_fmnist_noisy20"
ARMS = [  # (label, results folder, checkpoint file)
    ("wake, 60 epochs", WAKE, "wake.pt"),
    ("wake + 20 clean", "dream_fmnist_noisy20_continue", "dream.pt"),
    ("wake + recombination dreams (0.35)", "dream_fmnist_noisy20_recombine", "dream.pt"),
    ("wake + elastic dreams (0.2)", "dream_fmnist_noisy20_elastic", "dream.pt"),
    ("wake + late CutMix dreams (0.2)", "dream_fmnist_noisy20_cutmix_box", "dream.pt"),
    ("plain, 80 epochs", "baseline_fmnist_noisy20_plain80", "wake.pt"),
    ("CutMix 60 + 20 clean", "baseline_fmnist_noisy20_cutmix_then_clean", "wake.pt"),
    ("elastic 60 + 20 clean", "baseline_fmnist_noisy20_elastic_then_clean", "wake.pt"),
]


def sign_flip_p(d: np.ndarray) -> float:
    m = abs(d.mean())
    return float(np.mean([abs((d * s).mean()) >= m - 1e-12 for s in itertools.product([1, -1], repeat=len(d))]))


def history(folder: str, seed: int) -> list[dict]:
    with open(R / folder / f"seed{seed}" / "history.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def final_test(folder: str, seeds: list[int]) -> np.ndarray:
    return np.array([json.load(open(R / folder / f"seed{s}" / "summary.json"))["final"]["test_acc"] for s in seeds]) * 100


@torch.no_grad()
def memorization(folder: str, ckpt_name: str, seed: int) -> tuple[float, float]:
    cfg = load_config(R / WAKE / f"seed{seed}" / "config.yaml")
    noisy = load_splits(seed=seed, **cfg["data"])
    clean_cfg = {k: v for k, v in cfg["data"].items() if k != "label_noise"}
    true_y = load_splits(seed=seed, **clean_cfg).train.tensors[1]
    x, given_y = noisy.train.tensors
    flipped = given_y != true_y
    model = build_model(cfg["model"], noisy.in_channels, noisy.num_classes, noisy.image_size)
    model.load_state_dict(torch.load(R / folder / f"seed{seed}" / ckpt_name, map_location="cpu")["model"])
    pred = model.eval()(x[flipped]).argmax(1)
    return (pred == given_y[flipped]).float().mean().item() * 100, (pred == true_y[flipped]).float().mean().item() * 100


def wake_curve(seeds: list[int]) -> None:
    curves = np.array([[float(r["test_acc"]) * 100 for r in history(WAKE, s)] for s in seeds])
    trains = np.array([[float(r["train_acc"]) * 100 for r in history(WAKE, s)] for s in seeds])
    vals = np.array([[float(r["val_acc"]) for r in history(WAKE, s)] for s in seeds])
    mean = curves.mean(0)
    marks = [e for e in (1, 5, 10, 15, 20, 30, 40, 50, 60) if e <= len(mean)]
    print(f"== Wake models, 20% wrong training labels ({len(seeds)} seed(s))")
    print("  epoch      " + " ".join(f"{e:>6d}" for e in marks))
    print("  test acc   " + " ".join(f"{mean[e - 1]:6.2f}" for e in marks))
    print("  train acc  " + " ".join(f"{trains.mean(0)[e - 1]:6.2f}" for e in marks))
    peak = mean.argmax()
    print(f"  peak mean test accuracy {mean[peak]:.2f} at epoch {peak + 1}; final {mean[-1]:.2f}; "
          f"fall from peak {mean[peak] - mean[-1]:.2f} points")
    stop = np.array([c[v.argmax()] for c, v in zip(curves, vals)])
    d = stop - curves[:, -1]
    print(f"  early stopping (best val epoch): {stop.mean():.2f}, vs final {d.mean():+.2f}"
          + (f" ({(d > 0).sum()}/{len(d)} seeds, p {sign_flip_p(d):.3f})" if len(d) > 1 else ""))
    print("  (train acc is measured against the noisy labels; 80% means the wrong labels are not fitted)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    seeds = [0] if args.check else args.seeds
    wake_curve(seeds)
    if args.check:
        return

    refs = {
        "wake": final_test(WAKE, seeds),
        "+20 clean": final_test("dream_fmnist_noisy20_continue", seeds),
        "plain 80": final_test("baseline_fmnist_noisy20_plain80", seeds),
    }
    print(f"\n== Final test accuracy (%), {len(seeds)} seeds; changes in points (seeds better, p)")
    for label, folder, ckpt in ARMS:
        a = final_test(folder, seeds)
        cells = []
        for name, ref in refs.items():
            if ref is a or np.array_equal(ref, a):
                cells.append(f"{'':>24s}")
                continue
            d = a - ref
            cells.append(f"{name} {d.mean():+5.2f} ({(d > 0).sum()}/{len(d)}, {sign_flip_p(d):.3f})".rjust(24))
        wrong, right = zip(*(memorization(folder, ckpt, s) for s in seeds))
        print(f"  {label:36s} {a.mean():6.2f} ± {a.std():.2f}  {'  '.join(cells)}"
              f"  | flipped images: given label {np.mean(wrong):5.1f}%, true label {np.mean(right):5.1f}%")

    last = len(history(WAKE, seeds[0])) - 1  # the wake phase's final epoch
    plain = np.array([float(history("baseline_fmnist_noisy20_plain80", s)[last]["test_acc"]) for s in seeds]) * 100
    print(f"\nCheck: the 80-epoch plain runs match the wake models at the end of the wake phase: "
          f"{np.allclose(plain, refs['wake'])}")


if __name__ == "__main__":
    main()
