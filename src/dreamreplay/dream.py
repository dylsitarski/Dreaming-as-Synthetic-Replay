"""Dream-phase batches: distorted replay of training images, mixed with clean replay.

A dream strategy is a function `(x, y, strength, gen, num_classes) -> (x, target)`. `strength`
runs from 0 to 1: 0 returns the images unchanged, and 1 is the strongest setting (no class
information left for noise and recombination; calibrated for transformations, see below).
Strategies draw all randomness from `gen`, so runs are reproducible. `target` is class indices or
per-class probabilities (`num_classes` wide), as for `batch_fn` in `train.py`.

Three kinds: distortion (`gaussian_noise`, `input_dropout`), transformation (`gaussian_blur`,
`elastic`), which changes an image's shape or detail but keeps its content, and recombination
(`patch_recombine`, `patch_recombine_keep_label`, `cutmix_box`), which builds each dream from other
training images, or blends it with one (`interpolate`). `patch_recombine_label_only` is a control that keeps the images and changes only
the labels.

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


def input_dropout(
    x: torch.Tensor, y: torch.Tensor, strength: float, gen: torch.Generator, num_classes: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sparse dream: set each pixel to 0, the mean of the normalized images, with probability s.

    Dropout applied to the input layer (Srivastava et al., 2014), after Hoel's comparison of the
    sparseness of dreams with dropout. Unlike dropout, the kept pixels are not rescaled, which
    would raise the contrast of the image. At strength 1 the image is blank.
    """
    keep = torch.rand(x.shape, generator=gen) >= strength
    return x * keep, y


# Transformation dreams. Unlike noise, they never remove all class information (a blurred
# silhouette still says "shoe"), so strength 1 is calibrated instead: the plain wake models score
# about 28% on test images transformed at strength 1, and the two transformations lower accuracy
# alike at every strength (see the transformation entry in docs/progress-log.md).
BLUR_MAX_SIGMA = 8.0  # Gaussian blur width in pixels at strength 1
ELASTIC_MAX_SHIFT = 8.0  # RMS pixel displacement of elastic warps at strength 1
ELASTIC_SMOOTHNESS = 3.0  # width in pixels of the Gaussian that smooths the displacement field


def _smooth(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur of (n, c, h, w) images, edges extended (replicate padding)."""
    if sigma <= 0:
        return x
    radius = math.ceil(3 * sigma)
    t = torch.arange(-radius, radius + 1, dtype=x.dtype)
    k = torch.exp(-(t**2) / (2 * sigma**2))
    k = k / k.sum()
    n, c, h, w = x.shape
    x = x.reshape(n * c, 1, h, w)
    x = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, radius, radius), mode="replicate"), k.view(1, 1, -1, 1))
    return x.reshape(n, c, h, w)


def gaussian_blur(
    x: torch.Tensor, y: torch.Tensor, strength: float, gen: torch.Generator, num_classes: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Blur each image with a Gaussian of width `strength * BLUR_MAX_SIGMA` pixels.

    Keeps the coarse layout and removes detail, like the low-detail, gist-like imagery reported
    for dreams. Deterministic: `gen` is not used.
    """
    return _smooth(x, strength * BLUR_MAX_SIGMA), y


def elastic(
    x: torch.Tensor, y: torch.Tensor, strength: float, gen: torch.Generator, num_classes: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Warp each image with a smooth random displacement field (Simard et al., 2003).

    The field is uniform noise smoothed by a Gaussian of width ELASTIC_SMOOTHNESS pixels, then
    scaled so its RMS displacement is `strength * ELASTIC_MAX_SHIFT` pixels. Parts of the image
    keep their content but move and bend, like the unstable, morphing shapes reported in dreams.
    Pixels pulled from outside the image take the nearest edge value.
    """
    n, _, h, w = x.shape
    if strength == 0:
        return x, y
    field = _smooth(torch.rand(n, 2, h, w, generator=gen) * 2 - 1, ELASTIC_SMOOTHNESS)
    rms = field.pow(2).sum(1).mean((1, 2)).sqrt().view(n, 1, 1, 1)
    field = field / rms * (strength * ELASTIC_MAX_SHIFT)  # pixels
    rows, cols = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    src_x = (cols + field[:, 0]) * 2 / (w - 1) - 1  # grid_sample wants coordinates in [-1, 1]
    src_y = (rows + field[:, 1]) * 2 / (h - 1) - 1
    grid = torch.stack([src_x, src_y], dim=-1).to(x.dtype)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True), y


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


def patch_recombine_label_only(
    x: torch.Tensor, y: torch.Tensor, strength: float, gen: torch.Generator, num_classes: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """The labels of a recombination dream on the unchanged images.

    The control for image mixing: each image keeps its pixels, but its target mixes in the
    classes of the images that would have supplied its patches, by area, so the targets have
    the same distribution as those of `patch_recombine`.
    """
    return x, _recombine(x, y, strength, gen, num_classes)[1]


def interpolate(
    x: torch.Tensor, y: torch.Tensor, strength: float, gen: torch.Generator, num_classes: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Interpolation dream: blend each image with another image, labels mixed by the same weight.

    Mixup (Zhang et al., 2018) with a fixed weight instead of one drawn from a Beta distribution,
    so it can be swept like other strengths. The other image gets weight strength / 2, so
    strength 1 is an even blend of two images (a larger weight would make the other image the
    dominant one).
    """
    n = len(y)
    if n < 2:
        return x, F.one_hot(y, num_classes).float()
    donor = torch.randint(0, n - 1, (n,), generator=gen)
    donor += donor >= torch.arange(n)
    w = strength / 2
    onehot = F.one_hot(y, num_classes).float()
    return (1 - w) * x + w * x[donor], (1 - w) * onehot + w * onehot[donor]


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
    "input_dropout": input_dropout,
    "gaussian_blur": gaussian_blur,
    "elastic": elastic,
    "patch_recombine": patch_recombine,
    "patch_recombine_keep_label": patch_recombine_keep_label,
    "patch_recombine_label_only": patch_recombine_label_only,
    "cutmix_box": cutmix_box,
    "interpolate": interpolate,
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
