"""Make the figures of the final report (report/figures/*.pdf) from the results folders.

Usage:
    python experiments/make_report_figures.py

The order comparison uses the validation-picked runs listed in docs/progress-log.md (12-07 to 12-08
entries); the alternating, strength and rare-class figures read every seed's summary.json directly.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

R = Path("results")
OUT = Path("report/figures")
SEEDS = range(8)
BLUE, GREY = "#2a6fdb", "#9a9a9a"

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def final_acc(path: Path) -> np.ndarray:
    return np.array(
        [100 * json.loads((path / f"seed{s}" / "summary.json").read_text())["final"]["test_acc"] for s in SEEDS]
    )


def order_figure() -> None:
    # Change in test accuracy against the 60-epoch wake model (85.55%), mean of 8 seeds,
    # strengths picked by validation accuracy (docs/progress-log.md, 12-07 and 12-08 entries).
    rows = [
        ("Distorted 60, then clean 20", "CutMix, then clean", 1.33),
        ("Distorted 60, then clean 20", "Elastic (0.2), then clean", 0.96),
        ("Distorted 60, then clean 20", "Blur (0.1), then clean", -0.25),
        ("Augmented for all 80 epochs", "CutMix, 80 epochs", 0.53),
        ("Wake 60, then dream 20", "Recombination dreams (0.35)", 0.36),
        ("Wake 60, then dream 20", "Late CutMix dreams (0.2)", 0.29),
        ("Wake 60, then dream 20", "20 clean epochs (no dreams)", 0.05),
        ("Wake 60, then dream 20", "Elastic dreams (0.1)", -0.50),
        ("Wake 60, then dream 20", "Blur dreams (0.2)", -0.96),
    ]
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    y = np.arange(len(rows))[::-1]
    colors = [BLUE if g.startswith("Distorted") else GREY for g, _, _ in rows]
    ax.barh(y, [v for _, _, v in rows], color=colors, height=0.65)
    for yi, (_, _, v) in zip(y, rows):
        ax.text(v + (0.03 if v >= 0 else -0.03), yi, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right")
    ax.set_yticks(y, [f"{n}" for _, n, _ in rows])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlim(-1.4, 1.7)
    ax.set_xlabel("Change in test accuracy vs. the wake model (points)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, GREY)]
    labels = ["distorted first, then clean", "dreams after wake, or augmentation"]
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(OUT / "order.pdf")
    plt.close(fig)


def alternating_figure() -> None:
    cycles = [1, 2, 4, 10, 20]
    series = {
        "CutMix": [final_acc(R / "baseline_fmnist_cutmix_alternating" / f"cycles={c}").mean() for c in cycles],
        "Elastic (0.2)": [
            final_acc(
                R / "baseline_fmnist_elastic_then_clean" / "strength=0.2"
                if c == 1
                else R / "baseline_fmnist_elastic_alternating" / f"cycles={c}"
            ).mean()
            for c in cycles
        ],
    }
    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    x = np.arange(len(cycles))
    for (name, vals), c in zip(series.items(), (BLUE, GREY)):
        ax.plot(x, vals, "o-", color=c, label=name)
    ax.axhline(final_acc(R / "baseline_fmnist_cutmix_80").mean(), color="black", ls="--", lw=0.8)
    ax.text(x[0], final_acc(R / "baseline_fmnist_cutmix_80").mean() + 0.03, "CutMix, 80 epochs")
    ax.axhline(85.55, color="black", ls=":", lw=0.8)
    ax.text(x[0], 85.58, "wake model, 60 epochs")
    ax.set_xticks(x, [str(c) for c in cycles])
    ax.set_xlabel("Number of distorted/clean cycles")
    ax.set_ylabel("Test accuracy (%)")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.18))
    fig.tight_layout()
    fig.savefig(OUT / "alternating.pdf")
    plt.close(fig)


RARE = [("boot", 9, "Ankle boot"), ("sneaker", 7, "Sneaker"), ("trouser", 1, "Trouser"), ("bag", 8, "Bag")]


def rare_recall(path: Path, c: int, key: str = "test_confusion") -> np.ndarray:
    out = []
    for s in SEEDS:
        m = np.array(json.loads((path / f"seed{s}" / "summary.json").read_text())[key])
        out.append(100 * m[c, c] / m[c].sum())
    return np.array(out)


def rare_figure() -> None:
    arms = [
        ("Wake 60", lambda t, c: rare_recall(R / f"dream_fmnist_rare_{t}_continue" / "oversample=False", c, "wake_test_confusion")),
        ("+20 clean, oversampled", lambda t, c: rare_recall(R / f"dream_fmnist_rare_{t}_continue" / "oversample=True", c)),
        ("Elastic during training,\nends clean", lambda t, c: rare_recall(R / f"baseline_fmnist_rare_{t}_elastic_then_clean_oversampled", c)),
        ("Elastic during training,\nends distorted", lambda t, c: rare_recall(R / f"baseline_fmnist_rare_{t}_elastic_oversampled", c)),
        ("Late elastic dreams,\nends clean", lambda t, c: rare_recall(R / f"dream_fmnist_rare_{t}_elastic_then_clean", c)),
        ("Late elastic dreams,\nends distorted", lambda t, c: rare_recall(R / f"dream_fmnist_rare_{t}_elastic" / "oversample=True", c)),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 3.0), sharey=False)
    shades = ["#d0d0d0", "#b0b0b0", "#8a8a8a", "#6a6a6a", "#8fb3ee", BLUE]
    for ax, (tag, c, name) in zip(axes, RARE):
        vals = [f(tag, c) for _, f in arms]
        means = [v.mean() for v in vals]
        sds = [v.std() for v in vals]
        ax.bar(range(len(arms)), means, yerr=sds, color=shades, capsize=2, width=0.8)
        lo = min(means) - 6
        ax.set_ylim(max(lo, 0), 100)
        ax.yaxis.set_major_locator(plt.MultipleLocator(5))
        ax.set_title(name)
        ax.set_xticks([])
    axes[0].set_ylabel("Rare-class test accuracy (%)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=s) for s in shades]
    fig.legend(handles, [a for a, _ in arms], loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    fig.savefig(OUT / "rare_class.pdf")
    plt.close(fig)


def wake_acc(path: Path) -> np.ndarray:
    return np.array(
        [100 * json.loads((path / f"seed{s}" / "summary.json").read_text())["wake_final"]["test_acc"] for s in SEEDS]
    )


def strength_figure() -> None:
    # Change in test accuracy against each seed's own wake model, for patch-recombination dreams
    # of every strength, on clean labels and with 20% wrong training labels.
    strengths = [0.0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0]
    panels = [
        ("Clean labels", R / "dream_fmnist_recombine_rerun"),
        ("20% wrong labels", R / "dream_fmnist_noisy20_recombine_strength"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.6))
    for ax, (title, base) in zip(axes, panels):
        wake = wake_acc(base / "strength=0.0")
        d = np.array([final_acc(base / f"strength={s}") - wake for s in strengths])
        ax.errorbar(strengths, d.mean(1), yerr=d.std(1, ddof=1), color=BLUE, marker="o", ms=4, capsize=3)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(title)
    axes[0].set_ylabel("Change vs. wake model (points)")
    fig.supxlabel("Dream strength (expected share of patches replaced)", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "strength.pdf")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    order_figure()
    alternating_figure()
    strength_figure()
    try:
        rare_figure()
    except FileNotFoundError as e:
        print(f"rare-class figure skipped, missing results: {e.filename}")


if __name__ == "__main__":
    main()
