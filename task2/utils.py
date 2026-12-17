import json
import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch

from .config import ModelConfig, NUM_CLASSES
from .models import CustomResNet18


def seed_everything(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Use --device auto, cpu, cuda or cuda:N")
    if device.type == "cuda" and (
        not torch.cuda.is_available()
        or (device.index is not None and device.index >= torch.cuda.device_count())
    ):
        raise ValueError(f"CUDA device unavailable: {device}")
    return device


def ordered_class_names(class_to_idx: dict[str, int]) -> list[str]:
    if (
        not isinstance(class_to_idx, dict)
        or len(class_to_idx) != NUM_CLASSES
        or any(not isinstance(name, str) or type(index) is not int for name, index in class_to_idx.items())
        or set(class_to_idx.values()) != set(range(NUM_CLASSES))
    ):
        raise ValueError(f"Expected a class mapping to the {NUM_CLASSES} indices 0–{NUM_CLASSES - 1}")
    return sorted(class_to_idx, key=class_to_idx.__getitem__)


def save_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def save_checkpoint(path: Path, checkpoint: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as file:
        temporary_path = Path(file.name)
        try:
            torch.save(checkpoint, file)
            file.flush()
            os.fsync(file.fileno())
            file.close()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def load_trained_model(
    path: Path, device: torch.device, *, return_train_config: bool = False,
):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    class_to_idx = checkpoint["class_to_idx"]
    ordered_class_names(class_to_idx)
    model_config = ModelConfig(**checkpoint["model_config"])
    if model_config.num_classes != len(class_to_idx):
        raise ValueError("Checkpoint model output size and class mapping do not match")
    model = CustomResNet18(num_classes=model_config.num_classes, dropout=model_config.dropout,
                           gem=model_config.gem, cbam=model_config.cbam)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    result = (model.to(device).eval(), class_to_idx)
    if return_train_config:
        return (*result, checkpoint.get("train_config", {}))
    return result


def count_correct(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return logits.argmax(dim=1).eq(labels).sum()


def save_training_curves(history: list[dict], output_dir: Path) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    output_dir.mkdir(parents=True, exist_ok=True)
    epochs = [row["epoch"] for row in history]
    for metric, label in (("loss", "Cross-entropy loss"), ("accuracy", "Accuracy (%)")):
        fig = Figure(figsize=(8, 5), layout="constrained")
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        scale = 100 if metric == "accuracy" else 1
        for prefix, name in (("train", "Training"), ("val", "Internal validation")):
            ax.plot(epochs, [row[f"{prefix}_{metric}"] * scale for row in history], label=name)
        ax.set(xlabel="Epoch", ylabel=label)
        ax.grid(alpha=0.2)
        ax.legend()
        fig.savefig(output_dir / f"{metric}_curve.png", dpi=160)


def save_confusion_matrix(matrix: torch.Tensor, output: Path) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(11, 10), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    image = ax.imshow(matrix.numpy(), cmap="Blues", interpolation="nearest")
    ticks = list(range(0, matrix.shape[0], 20)) + [matrix.shape[0] - 1]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set(xlabel="Predicted class index", ylabel="True class index", title="CUB-200 confusion matrix")
    fig.colorbar(image, ax=ax, label="Number of images")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
