"""Train the wake phase's dream generator: a conditional VAE on each seed's training images.

Usage:
    python experiments/train_vae.py --config configs/vae_fmnist.yaml --seeds 0 1 2

`wake_run` in the config names a run_baseline.py output folder. For each seed, the VAE trains on
exactly the training split of <wake_run>/seed<k> (the same 2,000 images the classifier saw), so
the dream phase can sample from it without loading any data. Outputs go to
results/<name>/seed<k>/: vae.pt, history.csv (loss per epoch on the training and validation
images), config.yaml and samples.png (one row per class).
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
import yaml

from dreamreplay.data import denormalizer, load_splits, make_loader
from dreamreplay.utils import get_device, load_config, set_seed
from dreamreplay.vae import ConditionalVAE, vae_loss


@torch.no_grad()
def mean_loss(vae, loader, to_pixels, beta, device) -> dict:
    vae.eval()
    tot = {"loss": 0.0, "recon": 0.0, "kl": 0.0}
    n = 0
    for x, y in loader:
        x, y = to_pixels(x.to(device)).clamp(0, 1), y.to(device)
        for k, v in zip(tot, vae_loss(vae, x, y, beta)):
            tot[k] += v.item() * len(y)
        n += len(y)
    return {k: v / n for k, v in tot.items()}


def run(cfg: dict, seed: int, out_root: Path) -> None:
    set_seed(seed)
    device = get_device(cfg.get("device", "auto"))
    wake_cfg = load_config(Path(cfg["wake_run"]) / f"seed{seed}" / "config.yaml")
    splits = load_splits(seed=seed, **wake_cfg["data"])
    to_pixels = denormalizer(wake_cfg["data"]["name"])
    vcfg, tcfg = cfg["vae"], cfg["train"]

    vae = ConditionalVAE(splits.in_channels, splits.num_classes, splits.image_size, **vcfg).to(
        device
    )
    opt = torch.optim.Adam(vae.parameters(), lr=tcfg["lr"])
    train_loader = make_loader(splits.train, tcfg["batch_size"], shuffle=True, seed=seed)
    val_loader = make_loader(splits.val, 1000, shuffle=False)
    beta = tcfg.get("beta", 1.0)

    history = []
    for epoch in range(1, tcfg["epochs"] + 1):
        vae.train()
        for x, y in train_loader:
            x, y = to_pixels(x.to(device)).clamp(0, 1), y.to(device)
            opt.zero_grad()
            vae_loss(vae, x, y, beta)[0].backward()
            opt.step()
        if epoch % tcfg.get("log_every", 10) == 0 or epoch == tcfg["epochs"]:
            row = {"epoch": epoch}
            row.update(
                {
                    f"train_{k}": v
                    for k, v in mean_loss(vae, train_loader, to_pixels, beta, device).items()
                }
            )
            row.update(
                {
                    f"val_{k}": v
                    for k, v in mean_loss(vae, val_loader, to_pixels, beta, device).items()
                }
            )
            history.append(row)
            print(
                f"[vae seed {seed}] epoch {epoch:4d}  "
                + "  ".join(f"{k}={v:.1f}" for k, v in row.items() if k != "epoch")
            )

    out = out_root / cfg["name"] / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    torch.save({"model": vae.state_dict(), "args": dict(vcfg), "seed": seed}, out / "vae.pt")

    vae.eval()
    gen = torch.Generator().manual_seed(seed)
    k, temps = splits.num_classes, [0.5, 1.0, 1.5, 2.0]
    fig, axes = plt.subplots(k, 2 * len(temps), figsize=(2 * len(temps), k), squeeze=False)
    for j, t in enumerate(temps):
        imgs = vae.sample(torch.arange(k, device=device).repeat_interleave(2), t, gen).cpu()
        for i in range(2 * k):
            ax = axes[i // 2, 2 * j + i % 2]
            ax.imshow(imgs[i].permute(1, 2, 0).squeeze(), cmap="gray", vmin=0, vmax=1)
            ax.axis("off")
        axes[0, 2 * j].set_title(f"temperature {t:g}", fontsize=8, loc="left")
    fig.tight_layout()
    fig.savefig(out / "samples.png", dpi=100)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--out", default="results")
    args = p.parse_args()
    cfg = load_config(args.config)
    for s in args.seeds:
        run(cfg, s, Path(args.out))


if __name__ == "__main__":
    main()
