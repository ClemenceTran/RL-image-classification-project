"""Reproducible datasets and transforms for Intel natural-scene classification."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import datasets, transforms

CLASS_NAMES = ("buildings", "forest", "glacier", "mountain", "sea", "street")
IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class DataLoaders:
    train: DataLoader
    validation: DataLoader
    test: DataLoader
    class_names: tuple[str, ...]


def _transform(training: bool) -> transforms.Compose:
    if training:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.7, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class TransformDataset(Dataset):
    """Wrap an ImageFolder subset while applying a split-specific transform."""

    def __init__(self, dataset: Dataset, transform: Callable) -> None:
        self.dataset = dataset
        self.transform = transform

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int):
        image, label = self.dataset[index]
        return self.transform(image), label


def _validate_classes(folder: datasets.ImageFolder, path: Path) -> None:
    found = tuple(folder.classes)
    if found != CLASS_NAMES:
        raise ValueError(
            f"Expected classes {CLASS_NAMES} in {path}, but found {found}. "
            "Every class directory must be present and correctly named."
        )


def _resolve_splits(root: Path) -> tuple[Path, Path | None, Path]:
    # Supports Kaggle's seg_train/seg_test as well as conventional train/val/test.
    train = root / "train" if (root / "train").is_dir() else root / "seg_train"
    test = root / "test" if (root / "test").is_dir() else root / "seg_test"
    validation = root / "val" if (root / "val").is_dir() else None
    if not train.is_dir() or not test.is_dir():
        raise FileNotFoundError(
            f"Could not find training and test folders below {root}. Expected "
            "train/test or seg_train/seg_test."
        )
    return _resolve_class_directory(train), ( _resolve_class_directory(validation) if validation else None), _resolve_class_directory(test)


def _resolve_class_directory(split_directory: Path) -> Path:
    """Accept both `seg_train/class/...` and Kaggle's `seg_train/seg_train/class/...`."""
    expected = set(CLASS_NAMES)
    if expected.issubset({path.name for path in split_directory.iterdir() if path.is_dir()}):
        return split_directory
    nested = split_directory / split_directory.name
    if nested.is_dir() and expected.issubset({path.name for path in nested.iterdir() if path.is_dir()}):
        return nested
    return split_directory


def create_dataloaders(
    data_dir: str | Path,
    *,
    batch_size: int = 32,
    workers: int = 2,
    validation_fraction: float = 0.15,
    seed: int = 42,
) -> DataLoaders:
    """Create train/validation/test loaders without leaking test samples into training."""
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    root = Path(data_dir).expanduser().resolve()
    train_path, validation_path, test_path = _resolve_splits(root)

    full_train = datasets.ImageFolder(train_path)
    test_set = datasets.ImageFolder(test_path, transform=_transform(False))
    _validate_classes(full_train, train_path)
    _validate_classes(test_set, test_path)

    if validation_path:
        validation_set = datasets.ImageFolder(validation_path, transform=_transform(False))
        _validate_classes(validation_set, validation_path)
        train_set: Dataset = TransformDataset(full_train, _transform(True))
    else:
        validation_count = round(len(full_train) * validation_fraction)
        train_count = len(full_train) - validation_count
        generator = torch.Generator().manual_seed(seed)
        train_subset, validation_subset = random_split(full_train, [train_count, validation_count], generator=generator)
        train_set = TransformDataset(train_subset, _transform(True))
        validation_set = TransformDataset(validation_subset, _transform(False))

    # Pinned host memory helps CUDA transfers, but is unsupported by Apple's MPS backend.
    common = {"batch_size": batch_size, "num_workers": workers, "pin_memory": torch.cuda.is_available()}
    return DataLoaders(
        train=DataLoader(train_set, shuffle=True, **common),
        validation=DataLoader(validation_set, shuffle=False, **common),
        test=DataLoader(test_set, shuffle=False, **common),
        class_names=CLASS_NAMES,
    )
