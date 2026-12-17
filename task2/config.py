import argparse
from dataclasses import dataclass, fields
from pathlib import Path


TASK_DIR = Path(__file__).resolve().parent
DATA_ROOT = TASK_DIR.parent / "data"
CHECKPOINT_DIR = TASK_DIR / "checkpoints"
LOG_DIR = TASK_DIR / "logs"
RESULTS_DIR = TASK_DIR / "results"
BEST_MODEL = CHECKPOINT_DIR / "best_model.pth"

NUM_CLASSES = 200
IMAGE_SIZE = 224
EVAL_RESIZE = 256
RGB_MEAN = (0.5, 0.5, 0.5)
RGB_STD = (0.5, 0.5, 0.5)
CROP_MIN_SCALE = {"crop_only": 0.80, "crop_v2": 0.70}
AUGMENTATION_MODES = ("baseline", "improved", *CROP_MIN_SCALE)


@dataclass(frozen=True)
class ModelConfig:
    num_classes: int = NUM_CLASSES
    dropout: float = 0.2
    gem: bool = False
    cbam: bool = False


@dataclass(frozen=True)
class TrainConfig:
    data_root: Path = DATA_ROOT
    checkpoint_dir: Path = CHECKPOINT_DIR
    log_dir: Path = LOG_DIR
    epochs: int = 80
    batch_size: int = 16
    num_workers: int = 4
    seed: int = 42
    split_seed: int = 42
    val_fraction: float = 0.1
    lr: float = 3e-4
    weight_decay: float = 1e-4
    label_smoothing: float = 0.1
    min_lr: float = 0.0
    device: str = "auto"
    amp: bool = False
    augmentation: str = "improved"
    image_size: int = IMAGE_SIZE
    experiment_dir: Path | None = None
    resume: bool = False
    hard_class_sampling: bool = False
    hard_sampling_warmup: int = 10
    gem: bool = False
    cbam: bool = False


DEFAULT_TRAIN = TrainConfig()


def training_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train CustomResNet18 from scratch.")
    for field in fields(TrainConfig):
        name = field.name
        flag = "--" + name.replace("_", "-")
        default = getattr(DEFAULT_TRAIN, name)
        if isinstance(default, bool):
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=default)
        elif name == "experiment_dir":
            parser.add_argument(flag, type=Path, help="Keep this run's outputs together.")
        elif name == "augmentation":
            parser.add_argument(flag, choices=AUGMENTATION_MODES, default=default)
        else:
            parser.add_argument(flag, type=field.type, default=default)
    return parser
