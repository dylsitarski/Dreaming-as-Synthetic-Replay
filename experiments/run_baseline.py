"""Train the wake-phase baseline and save metrics plus a checkpoint for each seed.

Usage:
    python experiments/run_baseline.py --config configs/baseline_fmnist.yaml --seeds 0 1 2

With `train.clean_epochs`, clean epochs follow the augmented ones ("distorted first, then clean").
With `train.cycles: n` as well, the two alternate in n equal cycles: epochs/n augmented epochs,
then clean_epochs/n clean epochs, n times, always with the same optimizer and ending on clean.

Outputs go to results/<name>/seed<k>/: history.csv, summary.json, config.yaml, and wake.pt
(checkpoints are git-ignored). If the config has a `sweep` block, each swept value is trained in
turn and saved under results/<name>/<key>=<value>/seed<k>/.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
import yaml

from dreamreplay.augment import build_batch_fn
from dreamreplay.data import black_level, load_splits, make_loader, oversample
from dreamreplay.models import build_model
from dreamreplay.train import build_optimizer, confusion_matrix, fit
from dreamreplay.utils import expand_sweep, get_device, load_config, set_seed


def run(cfg: dict, seed: int, out_root: Path) -> dict:
    set_seed(seed)
    device = get_device(cfg.get("device", "auto"))
    tcfg = cfg["train"]

    splits = load_splits(seed=seed, **cfg["data"])
    # `train.oversample: true` repeats rare-class images in every epoch (augmented and clean) until
    # every class has as many as the largest; evaluation still uses the split as it is.
    train_ds = oversample(splits.train) if tcfg.get("oversample", False) else splits.train
    train_loader = make_loader(train_ds, tcfg["batch_size"], shuffle=True, seed=seed)
    eval_loaders = {
        "train": make_loader(splits.train, tcfg["eval_batch_size"], shuffle=False),
        "val": make_loader(splits.val, tcfg["eval_batch_size"], shuffle=False),
        "test": make_loader(splits.test, tcfg["eval_batch_size"], shuffle=False),
    }

    model = build_model(cfg["model"], splits.in_channels, splits.num_classes, splits.image_size)
    model.to(device)
    opt = build_optimizer(model, cfg["optim"])
    batch_fn = build_batch_fn(
        tcfg.get("augment"), black_level(cfg["data"]["name"]), splits.num_classes, seed
    )

    # Optional clean phase after augmented training ("distorted first, then clean"): the same
    # optimizer continues for `clean_epochs` more epochs on clean batches, logged as phase "clean".
    # With `cycles: n`, augmented and clean blocks alternate n times (see the module docstring).
    clean_epochs, cycles = tcfg.get("clean_epochs", 0), tcfg.get("cycles", 1)
    if tcfg["epochs"] % cycles or clean_epochs % cycles:
        raise ValueError(
            f"train.cycles ({cycles}) must divide epochs ({tcfg['epochs']}) and clean_epochs "
            f"({clean_epochs})"
        )
    if cycles > 1 and clean_epochs == 0:
        raise ValueError("train.cycles needs train.clean_epochs")
    common = dict(
        log_every=tcfg.get("log_every", 1), label_smoothing=tcfg.get("label_smoothing", 0.0)
    )
    history = []
    for _ in range(cycles):
        history = fit(
            model, train_loader, eval_loaders, opt, tcfg["epochs"] // cycles, device,
            phase="wake", history=history, batch_fn=batch_fn, **common,
        )
        if clean_epochs > 0:
            history = fit(
                model, train_loader, eval_loaders, opt, clean_epochs // cycles, device,
                phase="clean", history=history, **common,
            )

    out = out_root / cfg["name"] / cfg.get("run", "") / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    torch.save(
        {"model": model.state_dict(), "optim": opt.state_dict(), "seed": seed}, out / "wake.pt"
    )

    final = history[-1]
    best_val = max(history, key=lambda r: r["val_acc"])
    summary = {
        "seed": seed,
        "final": {k: final[k] for k in ("epoch", "train_acc", "val_acc", "test_acc", "gap")},
        "best_val_epoch": best_val["epoch"],
        "test_acc_at_best_val": best_val["test_acc"],
        "test_confusion": confusion_matrix(model, eval_loaders["test"], device, splits.num_classes),
    }
    if clean_epochs > 0:
        # The model before the last clean block (with one cycle: after all augmented epochs).
        last_augmented = tcfg["epochs"] + clean_epochs - clean_epochs // cycles
        before = next(r for r in history if r["epoch"] == last_augmented)
        summary["before_clean"] = {
            k: before[k] for k in ("epoch", "train_acc", "val_acc", "test_acc", "gap")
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

        df = pd.DataFrame([{"seed": s["seed"], **s["final"]} for s in summaries])
        label = f" for {run_cfg['run']}" if "run" in run_cfg else ""
        print(f"\nFinal metrics across seeds{label} (mean +/- std):")
        for col in ("train_acc", "val_acc", "test_acc", "gap"):
            print(f"  {col:10s} {df[col].mean():.4f} +/- {df[col].std(ddof=0):.4f}")


if __name__ == "__main__":
    main()
