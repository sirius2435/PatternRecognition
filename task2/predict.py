import argparse
import json
from pathlib import Path

import torch

from .config import BEST_MODEL, DEFAULT_TRAIN
from .dataset import build_eval_transform, load_rgb
from .utils import load_trained_model, ordered_class_names, resolve_device


@torch.no_grad()
def predict(image_path: Path, checkpoint_path: Path = BEST_MODEL, device: str = "auto") -> dict:
    model_device = resolve_device(device)
    model, class_to_idx, train_config = load_trained_model(
        checkpoint_path, model_device, return_train_config=True
    )
    classes = ordered_class_names(class_to_idx)
    image_size = train_config.get("image_size", 224)
    image = build_eval_transform(image_size)(load_rgb(image_path)).unsqueeze(0).to(model_device)
    confidence, index = model(image).softmax(dim=1).max(dim=1)
    class_idx = index.item()
    return {"class_name": classes[class_idx], "class_idx": class_idx, "confidence": confidence.item()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify one image using a Task 2 checkpoint.")
    parser.add_argument("image", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=BEST_MODEL)
    parser.add_argument("--device", default=DEFAULT_TRAIN.device)
    args = parser.parse_args()
    print(json.dumps(predict(args.image, args.checkpoint, args.device), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
