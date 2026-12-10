"""Training and evaluation loops.

`fit` runs one training phase. The wake phase and later the dream phase both call it, each with
its own loader and number of epochs, and both append to the same history.

A `batch_fn(x, y) -> (x, target)` can change every training batch before the model sees it:
data augmentation, mixup and CutMix do this now, and dream strategies can use the same hook.
`target` is either class indices or per-class probabilities (soft labels, used by mixup).
Evaluation always uses clean data and plain cross-entropy.
"""

from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader


def build_optimizer(model: nn.Module, cfg: dict) -> torch.optim.Optimizer:
    cfg = dict(cfg)
    name = cfg.pop("name", "adam")
    if name == "adam":
        return torch.optim.Adam(model.parameters(), **cfg)
    if name == "adamw":
        # Decoupled weight decay (Loshchilov & Hutter, 2019). Adam's own `weight_decay` is an L2
        # penalty that Adam rescales per parameter, so it does not shrink weights evenly.
        return torch.optim.AdamW(model.parameters(), **cfg)
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), **cfg)
    raise ValueError(f"Unknown optimizer {name!r}")


ECE_BINS = 15


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    """Loss, accuracy and expected calibration error (ECE, 15 equal-width confidence bins)."""
    model.eval()
    loss_sum, n = 0.0, 0
    confs, hits = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
        conf, pred = logits.softmax(1).max(1)
        confs.append(conf.cpu())
        hits.append((pred == y).float().cpu())
        n += len(y)
    conf, hit = torch.cat(confs), torch.cat(hits)
    return {"loss": loss_sum / n, "acc": hit.mean().item(), "ece": expected_calibration_error(conf, hit)}


@torch.no_grad()
def confusion_matrix(
    model: nn.Module, loader: DataLoader, device: torch.device, num_classes: int
) -> list[list[int]]:
    """Counts[true class][predicted class] on clean data, as nested lists (JSON-ready)."""
    model.eval()
    counts = torch.zeros(num_classes, num_classes, dtype=torch.long)
    for x, y in loader:
        pred = model(x.to(device)).argmax(1).cpu()
        counts += torch.bincount(y * num_classes + pred, minlength=num_classes**2).view(
            num_classes, num_classes
        )
    return counts.tolist()


def expected_calibration_error(conf: torch.Tensor, hit: torch.Tensor, bins: int = ECE_BINS) -> float:
    """Average |accuracy - confidence| over equal-width confidence bins, weighted by bin size."""
    idx = (conf * bins).long().clamp(max=bins - 1)
    ece = 0.0
    for b in range(bins):
        mask = idx == b
        if mask.any():
            ece += mask.float().mean().item() * (hit[mask].mean() - conf[mask].mean()).abs().item()
    return ece


BatchFn = Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]
# extra_loss(model) -> scalar added to every training step's loss (e.g. a weight anchor).
ExtraLoss = Callable[[nn.Module], torch.Tensor]


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    opt: torch.optim.Optimizer,
    device: torch.device,
    batch_fn: BatchFn | None = None,
    label_smoothing: float = 0.0,
    extra_loss: ExtraLoss | None = None,
) -> None:
    model.train()
    for x, y in loader:
        if batch_fn is not None:
            x, y = batch_fn(x, y)
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        loss = F.cross_entropy(model(x), y, label_smoothing=label_smoothing)
        if extra_loss is not None:
            loss = loss + extra_loss(model)
        loss.backward()
        opt.step()


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    eval_loaders: dict[str, DataLoader],
    opt: torch.optim.Optimizer,
    epochs: int,
    device: torch.device,
    phase: str = "wake",
    history: list[dict] | None = None,
    log_every: int = 1,
    batch_fn: BatchFn | None = None,
    label_smoothing: float = 0.0,
    extra_loss: ExtraLoss | None = None,
) -> list[dict]:
    """Train for `epochs` epochs and record metrics on every loader in `eval_loaders`.

    `eval_loaders` should include an un-shuffled copy of the training set under the key "train".
    The generalization gap is then computed from clean training accuracy, not the running
    accuracy measured during training.
    """
    history = [] if history is None else history
    start = history[-1]["epoch"] if history else 0
    for e in range(1, epochs + 1):
        train_epoch(model, train_loader, opt, device, batch_fn, label_smoothing, extra_loss)
        if e % log_every and e != epochs:
            continue
        row = {"epoch": start + e, "phase": phase}
        for split, loader in eval_loaders.items():
            for k, v in evaluate(model, loader, device).items():
                row[f"{split}_{k}"] = v
        if "train_acc" in row and "test_acc" in row:
            row["gap"] = row["train_acc"] - row["test_acc"]
        history.append(row)
        print(
            f"[{phase}] epoch {row['epoch']:4d}  "
            + "  ".join(f"{k}={v:.4f}" for k, v in row.items() if isinstance(v, float))
        )
    return history
