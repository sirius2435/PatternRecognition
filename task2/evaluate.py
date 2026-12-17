import argparse
import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .config import BEST_MODEL, DATA_ROOT, DEFAULT_TRAIN, RESULTS_DIR
from .dataset import BirdDataset, build_eval_transform
from .utils import load_trained_model, resolve_device, save_confusion_matrix


@torch.no_grad()
def evaluate(model, loader: DataLoader, device: torch.device, results_dir: Path) -> float:
    dataset = loader.dataset
    num_classes = len(dataset.classes)
    confusion = torch.zeros((num_classes, num_classes), dtype=torch.long)
    results_dir.mkdir(parents=True, exist_ok=True)
    model.eval()

    with (results_dir / "predictions.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("image_path", "true_idx", "true_class", "predicted_idx", "predicted_class", "confidence"))
        offset = 0
        for images, labels in loader:
            logits = model(images.to(device, non_blocking=True))
            confidence, predicted = logits.softmax(dim=1).max(dim=1)
            predicted = predicted.cpu()
            counts = torch.bincount(labels * num_classes + predicted, minlength=num_classes**2)
            confusion += counts.reshape(num_classes, num_classes)

            paths = dataset.samples[offset:offset + labels.numel()]
            for (path, _), true, pred, prob in zip(paths, labels.tolist(), predicted.tolist(), confidence.tolist()):
                writer.writerow((path.relative_to(dataset.split_dir), true, dataset.classes[true],
                                 pred, dataset.classes[pred], prob))
            offset += labels.numel()

    with (results_dir / "per_class_accuracy.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("class_idx", "class_name", "correct", "total", "accuracy"))
        for index, (name, correct, total) in enumerate(
            zip(dataset.classes, confusion.diag().tolist(), confusion.sum(dim=1).tolist())
        ):
            writer.writerow((index, name, correct, total, correct / total))

    correct = confusion.trace().item()
    total = confusion.sum().item()
    accuracy = correct / total
    save_confusion_matrix(confusion, results_dir / "confusion_matrix.png")
    print(f"Test Top-1 Accuracy: {accuracy:.2%} ({correct}/{total})")
    print(f"Per-class accuracy, predictions and confusion matrix saved to {results_dir}")
    return accuracy


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the best checkpoint on the course test data.")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--checkpoint", type=Path, default=BEST_MODEL)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--device", default=DEFAULT_TRAIN.device)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_TRAIN.batch_size)
    parser.add_argument("--num-workers", type=int, default=DEFAULT_TRAIN.num_workers)
    args = parser.parse_args()
    if args.batch_size < 1 or args.num_workers < 0:
        parser.error("batch size must be positive and workers cannot be negative")

    device = resolve_device(args.device)
    model, class_to_idx, train_config = load_trained_model(
        args.checkpoint, device, return_train_config=True
    )
    image_size = train_config.get("image_size", 224)
    dataset = BirdDataset(
        args.data_root / "val", transform=build_eval_transform(image_size), class_to_idx=class_to_idx
    )
    loader = DataLoader(
        dataset, batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=device.type == "cuda"
    )
    evaluate(model, loader, device, args.results_dir)


if __name__ == "__main__":
    main()
