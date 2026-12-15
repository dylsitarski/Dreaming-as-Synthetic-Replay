"""Plot data-free dreams: images inverted from a wake model toward each class.

Usage:
    python experiments/show_inverted_dreams.py results/baseline_fmnist/seed0 docs/figures/inverted_dreams.png

Each row uses one smoothness penalty (`tv`); the title of each image gives its target class and
the wake model's confidence in that class.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from dreamreplay.data import normalizer
from dreamreplay.data_free import INVERT_DEFAULTS, invert
from dreamreplay.models import build_model
from dreamreplay.utils import load_config

FMNIST_NAMES = [
    "T-shirt",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Boot",
]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("wake_dir")
    p.add_argument("out")
    p.add_argument("--tv", type=float, nargs="+", default=[0.1, 10.0])
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    cfg = load_config(Path(args.wake_dir) / "config.yaml")
    if cfg["data"]["name"] != "fashion_mnist":
        raise ValueError("Only Fashion-MNIST wake runs are supported")
    model = build_model(cfg["model"], 1, 10, 28)
    model.load_state_dict(torch.load(Path(args.wake_dir) / "wake.pt", map_location="cpu")["model"])
    model.eval()
    norm = normalizer("fashion_mnist")
    gen = torch.Generator().manual_seed(args.seed)
    classes = torch.arange(10)

    fig, axes = plt.subplots(len(args.tv), 10, figsize=(10, 1.25 * len(args.tv)), squeeze=False)
    for row, tv in zip(axes, args.tv):
        start = torch.rand(10, 1, 28, 28, generator=gen)
        dreams = invert(
            model, start, classes, norm, INVERT_DEFAULTS["steps"], INVERT_DEFAULTS["lr"], tv
        )
        with torch.no_grad():
            conf = model(norm(dreams)).softmax(1)[classes, classes]
        for ax, img, c, pc in zip(row, dreams, classes, conf):
            ax.imshow(img[0], cmap="gray", vmin=0, vmax=1)
            ax.set_title(f"{FMNIST_NAMES[c]} {pc:.2f}", fontsize=7)
            ax.axis("off")
        row[0].text(-4, 14, f"tv {tv:g}", ha="right", va="center", fontsize=8)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=120)


if __name__ == "__main__":
    main()
