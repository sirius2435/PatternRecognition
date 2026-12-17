import argparse
import random
from copy import copy
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset, Subset
from torchvision import transforms

from .config import AUGMENTATION_MODES, DATA_ROOT, DEFAULT_TRAIN, EVAL_RESIZE, IMAGE_SIZE, NUM_CLASSES
from .config import CROP_MIN_SCALE, RESULTS_DIR, RGB_MEAN, RGB_STD
from .utils import ordered_class_names, seed_everything


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def _resize_size(image_size: int) -> int:
    if image_size < 1:
        raise ValueError("image_size must be positive")
    return image_size + (EVAL_RESIZE - IMAGE_SIZE)


def build_train_transform(
    augmentation: str = DEFAULT_TRAIN.augmentation, image_size: int = IMAGE_SIZE,
) -> transforms.Compose:
    resize_size = _resize_size(image_size)
    if augmentation == "baseline":
        return transforms.Compose([
            transforms.Resize(resize_size),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
            transforms.ToTensor(),
            transforms.Normalize(RGB_MEAN, RGB_STD),
        ])
    if augmentation in CROP_MIN_SCALE:
        return transforms.Compose([
            transforms.RandomResizedCrop(
                image_size, scale=(CROP_MIN_SCALE[augmentation], 1.0), ratio=(0.90, 1.10)
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
            transforms.ToTensor(),
            transforms.Normalize(RGB_MEAN, RGB_STD),
        ])
    if augmentation != "improved":
        raise ValueError(f"Unknown augmentation mode: {augmentation}")
    return transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.80, 1.0), ratio=(0.90, 1.10)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomApply([
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.02),
        ], p=0.8),
        transforms.RandomRotation(degrees=10),
        transforms.ToTensor(),
        transforms.Normalize(RGB_MEAN, RGB_STD),
        transforms.RandomErasing(p=0.1, scale=(0.02, 0.08), ratio=(0.3, 3.3), value=0),
    ])


def build_eval_transform(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(_resize_size(image_size)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(RGB_MEAN, RGB_STD),
    ])


def load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


def _class_dirs(split_dir: Path) -> dict[str, Path]:
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {split_dir}")
    return {path.name: path for path in sorted(split_dir.iterdir()) if path.is_dir()}


def _check_class_dirs(split_dir: Path, class_dirs: dict[str, Path], class_to_idx: dict[str, int]):
    missing = sorted(class_to_idx.keys() - class_dirs.keys())
    unexpected = sorted(class_dirs.keys() - class_to_idx.keys())
    if missing or unexpected:
        raise ValueError(
            f"Class mismatch in {split_dir}: found {len(class_dirs)}, expected {len(class_to_idx)}. "
            f"Missing ({len(missing)}): {missing[:10]}; unexpected ({len(unexpected)}): {unexpected[:10]}"
        )


class BirdDataset(Dataset):
    def __init__(
        self, split_dir: Path, transform=None, class_to_idx: dict[str, int] | None = None
    ):
        self.split_dir = Path(split_dir)
        self.transform = transform
        class_dirs = _class_dirs(self.split_dir)
        if class_to_idx is None:
            if len(class_dirs) != NUM_CLASSES:
                raise ValueError(f"Expected {NUM_CLASSES} classes in {self.split_dir}, found {len(class_dirs)}")
            class_to_idx = {name: index for index, name in enumerate(class_dirs)}
        self.classes = ordered_class_names(class_to_idx)
        self.class_to_idx = class_to_idx
        _check_class_dirs(self.split_dir, class_dirs, self.class_to_idx)

        samples = []
        for name in self.classes:
            image_paths = sorted(
                path for path in class_dirs[name].rglob("*")
                if path.suffix.lower() in IMAGE_SUFFIXES and path.is_file()
            )
            if not image_paths:
                raise ValueError(f"No JPG, JPEG or PNG images found in {class_dirs[name]}")
            samples.extend((path, self.class_to_idx[name]) for path in image_paths)
        self.samples = tuple(samples)

    def with_transform(self, transform):
        dataset = copy(self)
        dataset.transform = transform
        return dataset

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        image = load_rgb(path)
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def stratified_indices(dataset: BirdDataset, val_fraction: float, seed: int) -> tuple[list[int], list[int]]:
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be between 0 and 1")
    groups = [[] for _ in dataset.classes]
    for index, (_, label) in enumerate(dataset.samples):
        groups[label].append(index)
    sparse_classes = [name for name, group in zip(dataset.classes, groups) if len(group) < 2]
    if sparse_classes:
        raise ValueError(f"Each class needs two images for a stratified split: {sparse_classes}")

    # Keep each class in both splits and allocate extra slots closest to its validation quota.
    val_size = max(len(groups), min(round(len(dataset) * val_fraction), len(dataset) - len(groups)))
    extra_slots = sorted(
        (slot - len(group) * val_fraction, label)
        for label, group in enumerate(groups)
        for slot in range(2, len(group))
    )
    counts = [1] * len(groups)
    for _, label in extra_slots[:val_size - len(groups)]:
        counts[label] += 1

    rng = random.Random(seed)
    train_indices, val_indices = [], []
    for group, count in zip(groups, counts):
        rng.shuffle(group)
        val_indices.extend(group[:count])
        train_indices.extend(group[count:])
    return train_indices, val_indices


def build_training_datasets(
    data_root: Path, val_fraction: float, seed: int, augmentation: str = DEFAULT_TRAIN.augmentation,
    *, check_test_classes: bool = True, image_size: int = IMAGE_SIZE,
):
    dataset = BirdDataset(data_root / "train", transform=build_train_transform(augmentation, image_size))
    if check_test_classes:
        test_dir = data_root / "val"
        _check_class_dirs(test_dir, _class_dirs(test_dir), dataset.class_to_idx)
    train_indices, val_indices = stratified_indices(dataset, val_fraction, seed)
    train = Subset(dataset, train_indices)
    internal_val = Subset(dataset.with_transform(build_eval_transform(image_size)), val_indices)
    return train, internal_val, dataset.class_to_idx


def build_hard_sampling_datasets(data_root: Path, val_fraction: float, seed: int, augmentation: str, image_size: int):
    """Keep the configured train fraction; divide held-out data between mining and model selection."""
    dataset = BirdDataset(data_root / "train", transform=build_train_transform(augmentation, image_size))
    groups = [[] for _ in dataset.classes]
    for index, (_, label) in enumerate(dataset.samples):
        groups[label].append(index)
    train_ids, mining_ids, val_ids = [], [], []
    rng = random.Random(seed)
    for group in groups:
        rng.shuffle(group)
        n = len(group)
        held_out = max(2, round(n * val_fraction))
        n_mine = held_out // 2
        n_val = held_out - n_mine
        if n - n_mine - n_val < 1:
            raise ValueError("Each class needs at least three images for train/mining/validation splits")
        train_ids.extend(group[:n - n_mine - n_val])
        mining_ids.extend(group[n - n_mine - n_val:n - n_val])
        val_ids.extend(group[n - n_val:])
    eval_transform = build_eval_transform(image_size)
    return (Subset(dataset, train_ids), Subset(dataset.with_transform(eval_transform), mining_ids),
            Subset(dataset.with_transform(eval_transform), val_ids), dataset.class_to_idx)


def save_augmentation_preview(
    data_root: Path, output: Path, seed: int, augmentation: str = DEFAULT_TRAIN.augmentation,
    image_size: int = IMAGE_SIZE,
) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    dataset = BirdDataset(data_root / "train")
    transform = build_train_transform(augmentation, image_size)
    seed_everything(seed)
    indices = random.sample(range(len(dataset)), 4)
    mean = torch.tensor(RGB_MEAN).view(3, 1, 1)
    std = torch.tensor(RGB_STD).view(3, 1, 1)
    fig = Figure(figsize=(13, 6.5), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 4)
    for column, index in enumerate(indices):
        image, label = dataset[index]
        name = dataset.classes[label].split(".", maxsplit=1)[-1].replace("_", " ")
        augmented = (transform(image) * std + mean).clamp(0, 1).permute(1, 2, 0)
        axes[0, column].imshow(image)
        axes[0, column].set_title(f"Original {column + 1}\n{name}", fontsize=10)
        axes[1, column].imshow(augmented.numpy())
        axes[1, column].set_title(f"Augmented {column + 1}", fontsize=10)
        for axis in axes[:, column]:
            axis.axis("off")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)


def main() -> None:
    parser = argparse.ArgumentParser(description="Save a preview of four training augmentations.")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "augmentation_preview.png")
    parser.add_argument("--seed", type=int, default=DEFAULT_TRAIN.seed)
    parser.add_argument("--augmentation", choices=AUGMENTATION_MODES, default=DEFAULT_TRAIN.augmentation)
    parser.add_argument("--image-size", type=int, default=DEFAULT_TRAIN.image_size)
    args = parser.parse_args()
    save_augmentation_preview(args.data_root, args.output, args.seed, args.augmentation, args.image_size)
    print(f"Saved augmentation preview to {args.output}")


if __name__ == "__main__":
    main()
