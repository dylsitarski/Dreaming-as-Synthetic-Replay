"""Training-time batch transforms: standard augmentation, mixup, and CutMix.

Each builder returns a `batch_fn(x, y) -> (x, target)` for `fit`. Images arrive normalized, so
padding uses the dataset's normalized black level, not 0 (0 is the mean intensity here). Every
transform draws from its own seeded random generators, so runs are reproducible.

Configured under `train.augment` in a config, for example:
    augment: {name: standard, max_shift: 2, flip: true}
    augment: {name: mixup, alpha: 0.4}
    augment: {name: cutmix, alpha: 1.0, prob: 0.5}
    augment: {name: dream, strategy: gaussian_blur, strength: 0.35, rho: 0.5}
"""

import math

import numpy as np
import torch
import torch.nn.functional as F

from dreamreplay.train import BatchFn


def standard(max_shift: int, flip: bool, fill: torch.Tensor, seed: int) -> BatchFn:
    """Random translation by up to `max_shift` pixels per axis, plus optional horizontal flips.

    The translation is the usual pad-and-random-crop: pad by `max_shift` with black, then crop
    back to the original size at a random offset, chosen separately for each image.
    """
    gen = torch.Generator().manual_seed(seed)

    def fn(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n, c, h, w = x.shape
        x = x.clone()
        if flip:
            mask = torch.rand(n, generator=gen) < 0.5
            x[mask] = x[mask].flip(-1)
        if max_shift > 0:
            s = max_shift
            padded = fill.expand(n, c, h + 2 * s, w + 2 * s).clone()
            padded[:, :, s : s + h, s : s + w] = x
            dy = torch.randint(0, 2 * s + 1, (n,), generator=gen).tolist()
            dx = torch.randint(0, 2 * s + 1, (n,), generator=gen).tolist()
            x = torch.stack([padded[i, :, dy[i] : dy[i] + h, dx[i] : dx[i] + w] for i in range(n)])
        return x, y

    return fn


def mixup(alpha: float, num_classes: int, seed: int) -> BatchFn:
    """Blend each image with another from the batch, and blend their labels the same way.

    The blend weight is drawn from Beta(alpha, alpha) once per batch (Zhang et al., 2018).
    Small alpha keeps most images nearly unmixed; alpha 1 makes every weight equally likely.
    """
    rng = np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(seed)

    def fn(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        lam = float(rng.beta(alpha, alpha))
        perm = torch.randperm(len(y), generator=gen)
        onehot = F.one_hot(y, num_classes).float()
        return lam * x + (1 - lam) * x[perm], lam * onehot + (1 - lam) * onehot[perm]

    return fn


def cutmix(alpha: float, prob: float, num_classes: int, seed: int) -> BatchFn:
    """Paste a rectangle from another image in the batch; labels mix by pasted area.

    With probability `prob` per batch (Yun et al., 2019). The kept fraction lam is drawn from
    Beta(alpha, alpha), the box covers about 1 - lam of the image, and lam is then recomputed
    from the box actually pasted, since boxes are clipped at the image edge.
    """
    rng = np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(seed)

    def fn(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if rng.random() >= prob:
            return x, y
        n, _, h, w = x.shape
        lam = float(rng.beta(alpha, alpha))
        perm = torch.randperm(n, generator=gen)
        cut_h, cut_w = int(h * math.sqrt(1 - lam)), int(w * math.sqrt(1 - lam))
        cy, cx = int(rng.integers(h)), int(rng.integers(w))
        y0, y1 = max(cy - cut_h // 2, 0), min(cy + cut_h // 2, h)
        x0, x1 = max(cx - cut_w // 2, 0), min(cx + cut_w // 2, w)
        x = x.clone()
        x[:, :, y0:y1, x0:x1] = x[perm, :, y0:y1, x0:x1]
        lam = 1 - (y1 - y0) * (x1 - x0) / (h * w)
        onehot = F.one_hot(y, num_classes).float()
        return x, lam * onehot + (1 - lam) * onehot[perm]

    return fn


def build_batch_fn(
    cfg: dict | None, fill: torch.Tensor, num_classes: int, seed: int
) -> BatchFn | None:
    """Build the transform named in `cfg` (the `train.augment` block), or None for no transform."""
    if not cfg or cfg.get("name", "none") == "none":
        return None
    cfg = dict(cfg)
    name = cfg.pop("name")
    if name == "standard":
        return standard(cfg.get("max_shift", 2), cfg.get("flip", True), fill, seed)
    if name == "mixup":
        return mixup(cfg["alpha"], num_classes, seed)
    if name == "cutmix":
        return cutmix(cfg["alpha"], cfg.get("prob", 0.5), num_classes, seed)
    if name == "dream":
        # A dream strategy used during wake training, for the "distorted first, then clean"
        # order: a fraction 1 - rho of every batch is dreamed, with the strategy's own labels.
        from dreamreplay.dream import dream_batch_fn

        return dream_batch_fn(
            cfg["strategy"], cfg["strength"], cfg.get("rho", 0.5), "original", num_classes, seed
        )
    raise ValueError(f"Unknown augmentation {name!r}")
