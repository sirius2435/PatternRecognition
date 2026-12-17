from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


@dataclass(frozen=True)
class SplitInventory:
    features: dict[str, tuple[Path, ...]]
    image_count: int
    features_without_image: int


@dataclass(frozen=True)
class FeatureSplit:
    X: np.ndarray
    y: np.ndarray
    paths: tuple[Path, ...]
    summary: dict


def inspect_split(split_dir: Path) -> SplitInventory:
    """清点类别及样本，以相同文件名的图片检查是否有 .pt 缺失。"""
    if not split_dir.is_dir():
        raise FileNotFoundError(f"找不到数据分区目录 {split_dir}")

    features = {}
    image_count = 0
    features_without_image = 0
    for class_dir in sorted(split_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        files = sorted(path for path in class_dir.iterdir() if path.is_file())
        feature_paths = tuple(path for path in files if path.suffix.lower() == ".pt")
        feature_stems = {path.stem for path in feature_paths}
        image_stems = {path.stem for path in files if path.suffix.lower() in IMAGE_SUFFIXES}
        if len(feature_stems) != len(feature_paths):
            raise ValueError(f"{class_dir} 有样本对应多个 .pt 文件")
        missing = image_stems - feature_stems
        if missing:
            raise ValueError(f"{class_dir} 有 {len(missing)} 个图片缺少 .pt，例如 {min(missing)}")
        if not feature_paths:
            raise ValueError(f"类别目录中没有 .pt 样本 {class_dir}")
        image_count += len(image_stems)
        features_without_image += len(feature_stems - image_stems)
        features[class_dir.name] = feature_paths
    return SplitInventory(features, image_count, features_without_image)


def select_classes(
    train: SplitInventory, val: SplitInventory, count: int
) -> dict[str, int]:
    common = sorted(train.features.keys() & val.features.keys())
    if len(common) < count:
        raise ValueError(f"train 和 val 只有 {len(common)} 个共同类别，需要 {count} 个")
    return {name: label for label, name in enumerate(common[:count])}


def load_feature(path: Path) -> np.ndarray:
    """当前数据集的 .pt 存储单个一维浮点 Tensor。"""
    try:
        obj = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(f"无法加载特征文件 {path}: {exc}") from exc
    if not isinstance(obj, torch.Tensor):
        detail = f"，字典键为 {list(obj)}" if isinstance(obj, dict) else ""
        raise ValueError(f"{path} 存储的是 {type(obj).__name__}{detail}，预期为 Tensor")
    if obj.ndim != 1 or obj.numel() == 0 or not obj.is_floating_point():
        raise ValueError(f"{path} 应为非空一维浮点 Tensor，实际为 {obj.shape} / {obj.dtype}")
    if obj.layout != torch.strided:
        raise ValueError(f"{path} 应为稠密特征 Tensor，实际布局为 {obj.layout}")
    try:
        vector = obj.detach().numpy()
    except (TypeError, RuntimeError) as exc:
        raise ValueError(f"{path} 无法将 {obj.dtype} 转为 NumPy 特征") from exc
    if not np.isfinite(vector).all():
        raise ValueError(f"{path} 包含 NaN 或 Inf")
    return vector


def load_split(
    inventory: SplitInventory,
    class_mapping: dict[str, int],
    expected_dimension: int | None = None,
    expected_dtype: str | None = None,
) -> FeatureSplit:
    """核验全分区的文件，只保留指定类别的特征用于实验。"""
    selected_vectors = []
    selected_labels = []
    selected_paths = []
    selected_counts = {}
    limits = [float("inf"), float("-inf")]
    selected_limits = limits.copy()
    dimension, dtype = expected_dimension, expected_dtype

    for name, paths in inventory.features.items():
        label = class_mapping.get(name)
        if label is not None:
            selected_counts[name] = len(paths)
        for path in paths:
            vector = load_feature(path)
            if dimension is None:
                dimension = vector.size
            if dtype is None:
                dtype = str(vector.dtype)
            if vector.size != dimension or str(vector.dtype) != dtype:
                raise ValueError(
                    f"{path} 的维度或类型不一致：期望 ({dimension},) / {dtype}，"
                    f"实际 {vector.shape} / {vector.dtype}"
                )
            low, high = float(vector.min()), float(vector.max())
            limits = [min(limits[0], low), max(limits[1], high)]
            if label is not None:
                selected_vectors.append(vector)
                selected_labels.append(label)
                selected_paths.append(path)
                selected_limits = [min(selected_limits[0], low), max(selected_limits[1], high)]

    missing = class_mapping.keys() - selected_counts.keys()
    if missing or not selected_vectors:
        raise ValueError(f"分区内选定类别缺少样本：{sorted(missing)}")
    all_counts = {name: len(paths) for name, paths in inventory.features.items()}
    summary = {
        "class_count": len(all_counts),
        "feature_file_count": sum(all_counts.values()),
        "image_count": inventory.image_count,
        "image_files_missing_feature": 0,
        "features_without_image": inventory.features_without_image,
        "feature_structure": "torch.Tensor",
        "feature_dimension": dimension,
        "feature_dtype": dtype,
        "feature_range": limits,
        "selected_feature_range": selected_limits,
        "selected_sample_count": len(selected_paths),
        "selected_samples_per_class": selected_counts,
    }
    return FeatureSplit(
        np.stack(selected_vectors).astype(np.float64),
        np.asarray(selected_labels, dtype=np.int64),
        tuple(selected_paths),
        summary,
    )
