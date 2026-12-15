"""Data-free dreams: dream images made from the model alone, never from training data.

In the data-free dream phase the model sees no training images (rho is 0). Each dream batch is
made from scratch:

- `invert`: start from random pixels and adjust them by gradient descent until the current model
  assigns each image to a randomly chosen class (model inversion). A total-variation penalty keeps
  the images smooth; pixels stay in the valid range. The model has no batch normalization, so
  there are no stored statistics to make the images look natural, and they usually do not.
- `vae`: samples from a conditional VAE trained on the wake phase's training images
  (`experiments/train_vae.py`), at a chosen latent temperature. The VAE has seen the data, but the
  dream phase only sees its samples.
- `noise`: the same random starting pixels without inversion (the control: does inversion matter,
  or would any off-distribution input do?).

The model then trains on the dreams toward one of two targets:

- `class` (reinforce): the class each dream was inverted toward, as in generative replay.
- `teacher`: the soft predictions of a frozen copy of the wake model (self-distillation).
- `uniform` (unlearn): equal probability for every class, so the model becomes less confident on
  its own dreams, as in Crick and Mitchison's "reverse learning" theory of REM sleep.

An optional anchor, `anchor * sum((w - w_wake)^2)` over all weights, keeps the model near the wake
model without using data.

Configured under `dream` in a config, for example:
    dream: {source: invert, labels: uniform, anchor: 0.0, epochs: 20,
            invert: {steps: 50, lr: 0.05, tv: 0.1}}
"""

import copy
import math
from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import nn

from dreamreplay.train import BatchFn

SOURCES = ("invert", "noise", "vae")
LABELS = ("class", "teacher", "uniform")
INVERT_DEFAULTS = {"steps": 50, "lr": 0.05, "tv": 0.1}


def total_variation(p: torch.Tensor) -> torch.Tensor:
    """Mean absolute difference between neighbouring pixels, per image, shape (n,)."""
    dh = (p[:, :, 1:, :] - p[:, :, :-1, :]).abs().mean((1, 2, 3))
    dw = (p[:, :, :, 1:] - p[:, :, :, :-1]).abs().mean((1, 2, 3))
    return dh + dw


def invert(
    model: nn.Module,
    pixels: torch.Tensor,
    classes: torch.Tensor,
    normalize: Callable[[torch.Tensor], torch.Tensor],
    steps: int,
    lr: float,
    tv: float,
) -> torch.Tensor:
    """Adjust `pixels` (in [0, 1]) so `model` assigns each image to `classes`.

    Only the pixels get gradients; the model's weights and their .grad are left untouched.
    """
    was_training = model.training
    model.eval()
    p = pixels.clone().requires_grad_(True)
    opt = torch.optim.Adam([p], lr=lr)
    for _ in range(steps):
        loss = F.cross_entropy(model(normalize(p)), classes) + tv * total_variation(p).mean()
        (grad,) = torch.autograd.grad(loss, p)
        p.grad = grad
        opt.step()
        with torch.no_grad():
            p.clamp_(0, 1)
    model.train(was_training)
    return p.detach()


def data_free_batch_fn(
    model: nn.Module,
    source: str,
    labels: str,
    num_classes: int,
    image_shape: tuple[int, int, int],
    normalize: Callable[[torch.Tensor], torch.Tensor],
    seed: int,
    invert_cfg: dict | None = None,
    vae: nn.Module | None = None,
    temperature: float = 1.0,
) -> BatchFn:
    """Build a `batch_fn` that ignores its input batch and returns a batch of fresh dreams.

    Dreams are inverted from `model` as it is at that step (not a frozen copy), so they follow the
    model as it changes during the dream phase. For `source="vae"`, pass the trained VAE as `vae`;
    `temperature` scales its latent samples.
    """
    if source not in SOURCES:
        raise ValueError(f"dream.source must be one of {SOURCES}, got {source!r}")
    if labels not in LABELS:
        raise ValueError(
            f"dream.labels must be one of {LABELS} for data-free dreams, got {labels!r}"
        )
    if source == "noise" and labels == "class":
        raise ValueError("noise dreams have no class to reinforce; use labels: uniform")
    if source == "vae" and vae is None:
        raise ValueError('source="vae" needs the trained VAE as `vae`')
    teacher = None
    if labels == "teacher":
        teacher = copy.deepcopy(model).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
    icfg = {**INVERT_DEFAULTS, **(invert_cfg or {})}
    gen = torch.Generator().manual_seed(seed)

    def fn(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = len(y)
        device = next(model.parameters()).device
        pixels = torch.rand((n, *image_shape), generator=gen).to(device)
        classes = torch.randint(num_classes, (n,), generator=gen).to(device)
        if source == "invert":
            pixels = invert(model, pixels, classes, normalize, **icfg)
        elif source == "vae":
            pixels = vae.sample(classes, temperature, gen)
        if labels == "class":
            target = classes
        elif labels == "teacher":
            with torch.no_grad():
                target = teacher(normalize(pixels)).softmax(1)
        else:
            target = torch.full((n, num_classes), 1 / num_classes, device=device)
        return normalize(pixels), target

    return fn


def placeholder_loader(
    num_batches: int, batch_size: int
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Stand-in for a training loader: `num_batches` empty batches that only carry a batch size.

    The data-free batch_fn replaces every batch, so no training image is ever loaded.
    """
    return [(torch.empty(batch_size, 0), torch.empty(batch_size, 0))] * num_batches


def weight_anchor(model: nn.Module, strength: float) -> Callable[[nn.Module], torch.Tensor] | None:
    """Return `extra_loss` for `fit`: strength * squared distance to the current weights."""
    if strength == 0:
        return None
    ref = [p.detach().clone() for p in model.parameters()]

    def loss(m: nn.Module) -> torch.Tensor:
        return strength * sum(((p - r) ** 2).sum() for p, r in zip(m.parameters(), ref))

    return loss


def steps_per_epoch(train_size: int, batch_size: int) -> int:
    """Dream steps per epoch: the same number of steps as one wake epoch."""
    return math.ceil(train_size / batch_size)
