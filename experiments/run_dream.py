"""Run the dream phase on top of saved wake-phase checkpoints, one run per seed.

Usage:
    python experiments/run_dream.py --config configs/dream_fmnist_noise.yaml --seeds 0 1 2

`wake_run` in the config names a run_baseline.py output folder, such as results/baseline_fmnist.
For each seed, the model, data split and metrics log are loaded from <wake_run>/seed<k>/, and
training continues with dream batches. The optimizer starts fresh with the wake phase's settings
unless the config sets `dream.optimizer: restore`. Epoch numbers continue from the
wake phase, so history.csv holds the whole run with a `phase` column (wake, then dream).

With `dream.source` set (invert or noise), the dream phase is data-free: no training image is
loaded, and every batch is made from the model alone or from a VAE trained in the wake phase (`vae_run`,
see experiments/train_vae.py and src/dreamreplay/data_free.py).

Outputs go to results/<name>/<key>=<value>/seed<k>/ as for run_baseline.py, with dream.pt in
place of wake.pt. With `dream.clean_epochs`, clean epochs follow the dream phase.
summary.json adds the wake-phase final metrics, so before/after is one lookup.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
import yaml

from dreamreplay.data import load_splits, make_loader, normalizer, oversample
from dreamreplay.data_free import (
    data_free_batch_fn,
    placeholder_loader,
    steps_per_epoch,
    weight_anchor,
)
from dreamreplay.dream import dream_batch_fn
from dreamreplay.models import build_model
from dreamreplay.train import build_optimizer, confusion_matrix, evaluate, fit
from dreamreplay.utils import expand_sweep, get_device, load_config, set_seed
from dreamreplay.vae import ConditionalVAE

def load_vae(cfg: dict, seed: int, splits, device) -> ConditionalVAE:
    """Load the dream generator trained by train_vae.py for this seed (`vae_run` in the config)."""
    ckpt = torch.load(Path(cfg["vae_run"]) / f"seed{seed}" / "vae.pt", map_location=device)
    vae = ConditionalVAE(splits.in_channels, splits.num_classes, splits.image_size, **ckpt["args"])
    vae.load_state_dict(ckpt["model"])
    return vae.to(device).eval()


FINAL_KEYS = ("epoch", "train_acc", "val_acc", "test_acc", "test_loss", "gap")


def run(cfg: dict, seed: int, out_root: Path) -> dict:
    set_seed(seed)
    device = get_device(cfg.get("device", "auto"))
    tcfg, dcfg = cfg["train"], cfg["dream"]

    wake_dir = Path(cfg["wake_run"]) / f"seed{seed}"
    wake_cfg = load_config(wake_dir / "config.yaml")
    ckpt = torch.load(wake_dir / "wake.pt", map_location=device)

    splits = load_splits(seed=seed, **wake_cfg["data"])
    # `dream.oversample: true` repeats rare-class images in the dream phase until every class has
    # as many as the largest (the control for dreams on data with a rare class).
    dream_train = oversample(splits.train) if dcfg.get("oversample", False) else splits.train
    train_loader = make_loader(dream_train, tcfg["batch_size"], shuffle=True, seed=seed)
    eval_loaders = {
        "train": make_loader(splits.train, tcfg["eval_batch_size"], shuffle=False),
        "val": make_loader(splits.val, tcfg["eval_batch_size"], shuffle=False),
        "test": make_loader(splits.test, tcfg["eval_batch_size"], shuffle=False),
    }

    model = build_model(
        wake_cfg["model"], splits.in_channels, splits.num_classes, splits.image_size
    )
    model.load_state_dict(ckpt["model"])
    model.to(device)
    # "fresh" (default): the same optimizer settings with new state. "restore": the wake phase's
    # optimizer state. Adam's state from the end of the wake phase was built while training loss
    # was near zero, so new gradients produce very large first steps and a sharp accuracy drop
    # (see the 2026-12-01 entries in docs/progress-log.md).
    # `dream.lr` overrides the wake phase's learning rate (the data-free dreams need a smaller one).
    opt = build_optimizer(model, {**wake_cfg["optim"], **({"lr": dcfg["lr"]} if "lr" in dcfg else {})})
    optimizer_mode = dcfg.get("optimizer", "fresh")
    if optimizer_mode == "restore":
        opt.load_state_dict(ckpt["optim"])
    elif optimizer_mode != "fresh":
        raise ValueError(f'dream.optimizer must be "restore" or "fresh", got {optimizer_mode!r}')

    extra_loss = None
    if "source" in dcfg:
        # Data-free dreams: the training loader is replaced by empty batches, and every batch is
        # made from the model alone.
        size = splits.image_size
        batch_fn = data_free_batch_fn(
            model,
            dcfg["source"],
            dcfg["labels"],
            splits.num_classes,
            (splits.in_channels, size, size),
            normalizer(wake_cfg["data"]["name"]),
            seed,
            dcfg.get("invert"),
            vae=load_vae(cfg, seed, splits, device) if dcfg["source"] == "vae" else None,
            temperature=dcfg.get("temperature", 1.0),
        )
        train_loader = placeholder_loader(
            steps_per_epoch(len(splits.train), tcfg["batch_size"]), tcfg["batch_size"]
        )
        extra_loss = weight_anchor(model, dcfg.get("anchor", 0.0))
    else:
        batch_fn = dream_batch_fn(
            dcfg["strategy"],
            dcfg["strength"],
            dcfg["rho"],
            dcfg.get("labels", "original"),
            splits.num_classes,
            seed,
            teacher=model,
        )

    # Wake histories predate the ECE column, so measure the wake model's test calibration here.
    wake_test_ece = evaluate(model, eval_loaders["test"], device)["ece"]
    wake_confusion = confusion_matrix(model, eval_loaders["test"], device, splits.num_classes)
    history = pd.read_csv(wake_dir / "history.csv").to_dict("records")
    wake_final = history[-1]
    history = fit(
        model,
        train_loader,
        eval_loaders,
        opt,
        dcfg["epochs"],
        device,
        phase="dream",
        history=history,
        log_every=tcfg.get("log_every", 1),
        batch_fn=batch_fn,
        extra_loss=extra_loss,
    )
    # Optional clean epochs after the dream phase (`dream.clean_epochs`): the same optimizer and
    # loader (oversampled if `dream.oversample`), no dreaming, logged as phase "clean".
    if dcfg.get("clean_epochs", 0) > 0:
        history = fit(
            model,
            train_loader,
            eval_loaders,
            opt,
            dcfg["clean_epochs"],
            device,
            phase="clean",
            history=history,
            log_every=tcfg.get("log_every", 1),
        )

    out = out_root / cfg["name"] / cfg.get("run", "") / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    torch.save(
        {"model": model.state_dict(), "optim": opt.state_dict(), "seed": seed}, out / "dream.pt"
    )

    final = history[-1]
    best_val = max(history, key=lambda r: r["val_acc"])
    summary = {
        "seed": seed,
        "final": {k: final[k] for k in FINAL_KEYS},
        "wake_final": {k: wake_final[k] for k in FINAL_KEYS},
        "test_ece": final["test_ece"],
        "wake_test_ece": wake_test_ece,
        "best_val_epoch": best_val["epoch"],
        "test_acc_at_best_val": best_val["test_acc"],
        "test_confusion": confusion_matrix(model, eval_loaders["test"], device, splits.num_classes),
        "wake_test_confusion": wake_confusion,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--out", default="results")
    args = p.parse_args()

    cfg = load_config(args.config)
    for run_cfg in expand_sweep(cfg):
        summaries = [run(run_cfg, s, Path(args.out)) for s in args.seeds]

        label = f" for {run_cfg['run']}" if "run" in run_cfg else ""
        print(f"\nTest accuracy, wake -> dream{label}:")
        for s in summaries:
            before, after = s["wake_final"]["test_acc"], s["final"]["test_acc"]
            print(f"  seed {s['seed']}: {before:.4f} -> {after:.4f} ({100 * (after - before):+.2f})")


if __name__ == "__main__":
    main()
