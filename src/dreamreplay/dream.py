"""Dream-phase batches: distorted replay of training images, mixed with clean replay.

A dream strategy is a function `(x, y, strength, gen, num_classes) -> (x, target)`. `strength`
runs from 0 to 1: 0 returns the images unchanged, and 1 leaves no class information in them.
Strategies draw all randomness from `gen`, so runs are reproducible. `target` is class indices or
per-class probabilities (`num_classes` wide), as for `batch_fn` in `train.py`.

Two kinds so far: distortion (`gaussian_noise`) and recombination (`patch_recombine`,
`patch_recombine_keep_label`), which builds each dream from patches of other training images.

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
    [torch.Tensor, torch.Tensor, float, torch.Generator, int], tuple[torch.Tensor, torch.Tensor]
]

# Recombination dreams cut each image into a GRID x GRID grid of patches (7 x 7 pixels for
# 28 x 28 images, 8 x 8 for 32 x 32).
GRID = 4


def gaussian_noise(
    x: torch.Tensor, y: torch.Tensor, strength: float, gen: torch.Generator, num_classes: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Blend each image with Gaussian noise: sqrt(1 - s) * x + sqrt(s) * noise.

    The blend preserves variance (as in diffusion models), so normalized images keep roughly
    unit scale at every strength. A change in accuracy then reflects lost information, not a
    change in input scale. At strength 1 the image is pure noise.
    """
    noise = torch.randn(x.shape, generator=gen)
    return math.sqrt(1 - strength) * x + math.sqrt(strength) * noise, y


def _recombine(
    x: torch.Tensor, y: torch.Tensor, strength: float, gen: torch.Generator, num_classes: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Replace each patch, with probability `strength`, by the same patch of another image.

    Every replaced patch comes from its own randomly chosen image (never the image itself), so
    at strength 1 an image is a collage of up to GRID * GRID other images and says nothing about
    its own class. Patches keep their position, so a dream is a plausible layout of real
    content. Returns the images and soft targets: each class weighted by the share of the
    image's area it supplied, as in CutMix (Yun et al., 2019).
    """
    n, _, h, w = x.shape
    if n < 2:
        return x, F.one_hot(y, num_classes).float()
    if h % GRID or w % GRID:
        raise ValueError(f"Image size {h}x{w} is not divisible by GRID={GRID}")
    replace = torch.rand(n, GRID, GRID, generator=gen) < strength
    # Donor for each patch: uniform over the other n - 1 images.
    donor = torch.randint(0, n - 1, (n, GRID, GRID), generator=gen)
    donor += donor >= torch.arange(n).view(n, 1, 1)

    def to_pixels(t: torch.Tensor) -> torch.Tensor:
        return t.repeat_interleave(h // GRID, 1).repeat_interleave(w // GRID, 2)

    rows, cols = torch.arange(h).view(h, 1), torch.arange(w).view(1, w)
    pasted = x[to_pixels(donor), :, rows, cols].permute(0, 3, 1, 2)  # (n, c, h, w)
    x = torch.where(to_pixels(replace).unsqueeze(1), pasted, x)

    onehot = F.one_hot(y, num_classes).float()
    share = replace.float() / GRID**2  # area share of each patch that was replaced
    target = (1 - share.sum((1, 2))).unsqueeze(1) * onehot
    target += (share.unsqueeze(-1) * onehot[donor]).sum((1, 2))
    return x, target


def patch_recombine(
    x: torch.Tensor, y: torch.Tensor, strength: float, gen: torch.Generator, num_classes: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Recombination dream labeled by content: a fraction `strength` of the patches (on
    average) come from other images, and the label mixes their classes by area."""
    return _recombine(x, y, strength, gen, num_classes)


def patch_recombine_keep_label(
    x: torch.Tensor, y: torch.Tensor, strength: float, gen: torch.Generator, num_classes: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """The same recombined images, but each keeps its own original label, as noise dreams do.

    The control for label mixing: at high strength these labels no longer match the content.
    """
    return _recombine(x, y, strength, gen, num_classes)[0], y


def cutmix_box(
    x: torch.Tensor, y: torch.Tensor, strength: float, gen: torch.Generator, num_classes: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Standard CutMix as a dream: paste one box from one other image, labels mixed by area.

    The control for `patch_recombine`: the same expected share of pasted area (`strength`), but
    in one box from one donor instead of grid patches from many. The box is square, covers a
    fraction `strength` of the image (rounded to whole pixels) and lies fully inside it, at a
    random position for each image. Unlike CutMix during training (augment.cutmix), the area is
    fixed rather than drawn from a Beta distribution, so it can be swept like other strengths.
    """
    n, _, h, w = x.shape
    if n < 2:
        return x, F.one_hot(y, num_classes).float()
    bh, bw = round(math.sqrt(strength) * h), round(math.sqrt(strength) * w)
    donor = torch.randint(0, n - 1, (n,), generator=gen)
    donor += donor >= torch.arange(n)
    top = torch.randint(0, h - bh + 1, (n,), generator=gen)
    left = torch.randint(0, w - bw + 1, (n,), generator=gen)
    rows, cols = torch.arange(h).view(1, h, 1), torch.arange(w).view(1, 1, w)
    inside = (
        (rows >= top.view(n, 1, 1))
        & (rows < (top + bh).view(n, 1, 1))
        & (cols >= left.view(n, 1, 1))
        & (cols < (left + bw).view(n, 1, 1))
    )
    x = torch.where(inside.unsqueeze(1), x[donor], x)
    share = bh * bw / (h * w)
    onehot = F.one_hot(y, num_classes).float()
    return x, (1 - share) * onehot + share * onehot[donor]


STRATEGIES: dict[str, Strategy] = {
    "gaussian_noise": gaussian_noise,
    "patch_recombine": patch_recombine,
    "patch_recombine_keep_label": patch_recombine_keep_label,
    "cutmix_box": cutmix_box,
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
        xd, td = dream(x[dreamed], y[dreamed], strength, gen, num_classes)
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
