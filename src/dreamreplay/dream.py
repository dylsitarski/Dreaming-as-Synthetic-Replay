"""Dream-phase batches: distorted replay of training images, mixed with clean replay.

A dream strategy is a function `(x, y, strength, gen) -> (x, target)`. `strength` runs from 0
to 1: 0 returns the images unchanged, and 1 leaves no class information in them. Strategies
draw all randomness from `gen`, so runs are reproducible. `target` is class indices or per-class
probabilities, as for `batch_fn` in `train.py`.

`dream_batch_fn` turns a strategy into a `batch_fn` for `fit`. In each batch, a fraction `rho`
of the images stay clean and the rest are dreamed, freshly every batch (see the protocol in
docs/: rho 1 is clean continuation, rho 0 is dream only). Labels for dreamed images are either
the strategy's own targets ("original") or the soft predictions of a frozen copy of the wake
model ("teacher").

Configured under `dream` in a config, for example:
    dream: {strategy: gaussian_noise, strength: 0.5, rho: 0.5, labels: original, epochs: 20}
"""

import copy
import math
from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import nn

from dreamreplay.train import BatchFn

Strategy = Callable[
    [torch.Tensor, torch.Tensor, float, torch.Generator], tuple[torch.Tensor, torch.Tensor]
]


def gaussian_noise(
    x: torch.Tensor, y: torch.Tensor, strength: float, gen: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Blend each image with Gaussian noise: sqrt(1 - s) * x + sqrt(s) * noise.

    The blend preserves variance (as in diffusion models), so normalized images keep roughly
    unit scale at every strength. A change in accuracy then reflects lost information, not a
    change in input scale. At strength 1 the image is pure noise.
    """
    noise = torch.randn(x.shape, generator=gen)
    return math.sqrt(1 - strength) * x + math.sqrt(strength) * noise, y


STRATEGIES: dict[str, Strategy] = {
    "gaussian_noise": gaussian_noise,
}


def _as_probs(target: torch.Tensor, num_classes: int) -> torch.Tensor:
    return target if target.is_floating_point() else F.one_hot(target, num_classes).float()


def dream_batch_fn(
    strategy: str,
    strength: float,
    rho: float,
    labels: str,
    num_classes: int,
    seed: int,
    teacher: nn.Module | None = None,
) -> BatchFn:
    """Build a `batch_fn` that dreams a fraction 1 - rho of every batch.

    For `labels="teacher"`, pass the wake model as `teacher`; a frozen copy is kept, so later
    training does not change the labels it gives.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown dream strategy {strategy!r}; choose from {list(STRATEGIES)}")
    if not 0 <= strength <= 1 or not 0 <= rho <= 1:
        raise ValueError(f"strength and rho must be in [0, 1], got {strength} and {rho}")
    if labels == "teacher":
        if teacher is None:
            raise ValueError('labels="teacher" needs the wake model as `teacher`')
        teacher = copy.deepcopy(teacher).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
    elif labels != "original":
        raise ValueError(f'labels must be "original" or "teacher", got {labels!r}')
    dream = STRATEGIES[strategy]
    gen = torch.Generator().manual_seed(seed)

    def fn(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n_dream = round((1 - rho) * len(y))
        if n_dream == 0:
            return x, y
        dreamed = torch.zeros(len(y), dtype=torch.bool)
        dreamed[torch.randperm(len(y), generator=gen)[:n_dream]] = True
        xd, td = dream(x[dreamed], y[dreamed], strength, gen)
        if labels == "teacher":
            device = next(teacher.parameters()).device
            with torch.no_grad():
                td = teacher(xd.to(device)).softmax(1).cpu()
        x = x.clone()
        x[dreamed] = xd
        if td.is_floating_point():
            target = _as_probs(y, num_classes)
            target[dreamed] = td
        else:
            target = y.clone()
            target[dreamed] = td
        return x, target

    return fn
