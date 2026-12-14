"""Dataset loading as in-memory tensors, with class-balanced subsampling.

Everything is held as tensors (not lazy torchvision datasets). That keeps training fast on CPU
and lets dream strategies work on whole batches of images directly.
"""

from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets

_DATASETS = {
    "mnist": datasets.MNIST,
    "fashion_mnist": datasets.FashionMNIST,
    "cifar10": datasets.CIFAR10,
}

# Per-channel mean/std of each full training set.
_STATS = {
    "mnist": ((0.1307,), (0.3081,)),
    "fashion_mnist": ((0.2860,), (0.3530,)),
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
}


@dataclass
class Splits:
    train: TensorDataset
    val: TensorDataset
    test: TensorDataset
    in_channels: int
    num_classes: int
    image_size: int


def _to_tensors(ds) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.as_tensor(ds.data)
    if x.ndim == 3:  # (N, H, W) grayscale
        x = x.unsqueeze(1)
    else:  # CIFAR stores (N, H, W, C)
        x = x.permute(0, 3, 1, 2)
    x = x.float().div(255.0)
    y = torch.as_tensor(ds.targets, dtype=torch.long)
    return x, y


def _normalize(x: torch.Tensor, name: str) -> torch.Tensor:
    mean, std = _STATS[name]
    mean = torch.tensor(mean).view(1, -1, 1, 1)
    std = torch.tensor(std).view(1, -1, 1, 1)
    return (x - mean) / std


def normalizer(name: str):
    """Return a function that maps pixels in [0, 1] to the model's normalized input scale."""
    mean, std = (torch.tensor(v).view(1, -1, 1, 1) for v in _STATS[name])
    return lambda x: (x - mean.to(x.device)) / std.to(x.device)


def denormalizer(name: str):
    """Return the inverse of `normalizer`: normalized images back to pixels in [0, 1]."""
    mean, std = (torch.tensor(v).view(1, -1, 1, 1) for v in _STATS[name])
    return lambda x: x * std.to(x.device) + mean.to(x.device)


def black_level(name: str) -> torch.Tensor:
    """Value of a black pixel after normalization, shape (1, C, 1, 1).

    Use it to pad or fill images. 0 is not black here: it is the dataset's mean intensity.
    """
    channels = len(_STATS[name][0])
    return _normalize(torch.zeros(1, channels, 1, 1), name)


def _balanced_indices(y: torch.Tensor, per_class: int, gen: torch.Generator) -> torch.Tensor:
    idx = []
    for c in y.unique():
        cls = (y == c).nonzero(as_tuple=True)[0]
        if per_class > len(cls):
            raise ValueError(f"Requested {per_class} samples of class {c}, only {len(cls)} exist")
        idx.append(cls[torch.randperm(len(cls), generator=gen)[:per_class]])
    return torch.cat(idx)


def load_splits(
    name: str,
    train_size: int,
    val_size: int = 5000,
    root: str = "data",
    seed: int = 0,
    class_counts: dict[int, int] | None = None,
    label_noise: float = 0.0,
) -> Splits:
    """Load a dataset and return a small class-balanced train set, a val set, and the full test set.

    The val set is drawn from training images that are *not* in the train subset, so that
    hyperparameters such as dream distortion strength can be tuned without touching test data.

    `class_counts` makes some classes rare, e.g. {9: 20} keeps only 20 training images of class 9.
    The kept images are a random subset of that class's balanced draw, and the dropped ones are
    not moved to the val set, so every other training image and the val and test sets are the
    same as in the balanced split with the same seed.

    `label_noise` gives a fraction of the *training* images a wrong label: exactly
    round(label_noise * n) images, each relabeled to a uniformly random other class. The val and
    test labels stay correct. The noise uses its own random stream, so the images in every split
    are the same as without noise.
    """
    if name not in _DATASETS:
        raise ValueError(f"Unknown dataset {name!r}; choose from {list(_DATASETS)}")
    cls = _DATASETS[name]
    x_tr, y_tr = _to_tensors(cls(root, train=True, download=True))
    x_te, y_te = _to_tensors(cls(root, train=False, download=True))
    x_tr, x_te = _normalize(x_tr, name), _normalize(x_te, name)

    num_classes = int(y_tr.max()) + 1
    gen = torch.Generator().manual_seed(seed)
    train_idx = _balanced_indices(y_tr, train_size // num_classes, gen)

    remaining = torch.ones(len(y_tr), dtype=torch.bool)
    remaining[train_idx] = False
    pool = remaining.nonzero(as_tuple=True)[0]
    val_idx = pool[torch.randperm(len(pool), generator=gen)[:val_size]]

    if class_counts:
        # _balanced_indices draws each class in random order, so the first `count` indices of a
        # class are a random subset of its balanced draw.
        keep = torch.ones(len(train_idx), dtype=torch.bool)
        for c, count in class_counts.items():
            pos = (y_tr[train_idx] == int(c)).nonzero(as_tuple=True)[0]
            if count > len(pos):
                raise ValueError(f"class_counts asks for {count} of class {c}, the split has {len(pos)}")
            keep[pos[count:]] = False
        train_idx = train_idx[keep]

    y_train = y_tr[train_idx].clone()
    if label_noise:
        if not 0 < label_noise < 1:
            raise ValueError(f"label_noise must be in [0, 1), got {label_noise}")
        noise_gen = torch.Generator().manual_seed(1_000_003 + seed)
        flip = torch.randperm(len(y_train), generator=noise_gen)[: round(label_noise * len(y_train))]
        # Adding 1..C-1 (mod C) always gives a different class, each with equal probability.
        shift = torch.randint(1, num_classes, (len(flip),), generator=noise_gen)
        y_train[flip] = (y_train[flip] + shift) % num_classes

    return Splits(
        train=TensorDataset(x_tr[train_idx], y_train),
        val=TensorDataset(x_tr[val_idx], y_tr[val_idx]),
        test=TensorDataset(x_te, y_te),
        in_channels=x_tr.shape[1],
        num_classes=num_classes,
        image_size=x_tr.shape[-1],
    )


def oversample(ds: TensorDataset) -> TensorDataset:
    """Repeat the images of rarer classes until every class has as many as the largest one.

    A class with n images, short of the largest count m, gets its images repeated in order and
    cut at m, so each image appears m // n or m // n + 1 times.
    """
    x, y = ds.tensors
    counts = torch.bincount(y)
    m = int(counts.max())
    idx = []
    for c, n in enumerate(counts.tolist()):
        if n == 0:
            continue
        cls = (y == c).nonzero(as_tuple=True)[0]
        idx.append(cls.repeat((m + n - 1) // n)[:m])
    idx = torch.cat(idx)
    return TensorDataset(x[idx], y[idx])


def make_loader(ds: TensorDataset, batch_size: int, shuffle: bool, seed: int = 0) -> DataLoader:
    gen = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=gen)
