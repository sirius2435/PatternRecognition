"""Run from the project root with python -m task2.evaluate_tta."""
import argparse
import csv
import hashlib
from pathlib import Path
from time import monotonic

import torch
from torch.utils.data import DataLoader
from torchvision import transforms as T

from .config import DATA_ROOT, RGB_MEAN, RGB_STD, TASK_DIR
from .dataset import BirdDataset, build_training_datasets
from .train import split_fingerprint
from .utils import load_trained_model, save_confusion_matrix, save_json


MEMBERS = {42: "crop_ablation_rrc_256_seed42", 123: "crop_only_ensemble_seed123",
           2024: "crop_only_ensemble_seed2024"}
# torchvision orders each group of five as TL, TR, BL, BR, center.
VIEWS = {"center": [4], "flip": [4, 9], "five": list(range(5)), "ten": list(range(10))}


class Views:
    def __init__(self, indices):
        self.indices = indices
        self.resize = T.Resize(288)
        self.crops = T.TenCrop(256)
        self.normalize = T.Compose([T.ToTensor(), T.Normalize(RGB_MEAN, RGB_STD)])

    def __call__(self, image):
        crops = self.crops(self.resize(image))
        return torch.stack([self.normalize(crops[i]) for i in self.indices])


@torch.inference_mode()
def evaluate(models, dataset, samples, mapping, methods, out, device):
    out.mkdir()
    indices = sorted({i for name in methods for i in VIEWS[name]})
    dataset.transform = Views(indices)
    loader = DataLoader(dataset, batch_size=16, num_workers=4, pin_memory=True, prefetch_factor=1)
    scores = {name: [] for name in methods}
    start = monotonic()
    for step, (images, labels) in enumerate(loader, 1):
        images = images.to(device, non_blocking=True)
        by_view = {}
        for i, crop in zip(indices, images.unbind(1)):
            crop = crop.contiguous()
            by_view[i] = torch.stack([model(crop).softmax(1) for model in models]).mean(0)
        for name in methods:
            scores[name].append(torch.stack([by_view[i] for i in VIEWS[name]]).mean(0).cpu())
        if step == 1 or step % 10 == 0 or step == len(loader):
            print(out.name, step, '/', len(loader), round(monotonic() - start, 1), 's', flush=True)

    names = sorted(mapping, key=mapping.get)
    n = len(names)
    targets = torch.tensor([y for _, y in samples])
    result = {}
    for name in methods:
        probs = torch.cat(scores[name])
        if not torch.isfinite(probs).all() or probs.shape != (len(samples), n):
            raise ValueError("Invalid predictions")
        confidence, pred = probs.max(1)
        hit = pred == targets
        if name == "center":
            reference = hit
        result[name] = dict(views=len(VIEWS[name]), correct=int(hit.sum()), total=len(samples),
                            accuracy=int(hit.sum()) / len(samples), fixed=int((hit & ~reference).sum()),
                            lost=int((~hit & reference).sum()))
        print(out.name, name, result[name], flush=True)
        matrix = torch.bincount(targets * n + pred, minlength=n*n).reshape(n, n)
        save_confusion_matrix(matrix, out / f"{name}_confusion_matrix.png")
        with (out / f"{name}_predictions.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["image_path", "true_class", "predicted_class", "confidence"])
            for (path, y), k, p in zip(samples, pred.tolist(), confidence.tolist()):
                writer.writerow([str(path), names[y], names[k], p])
        with (out / f"{name}_per_class.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["class_name", "correct", "total", "accuracy"])
            for i, label in enumerate(names):
                good, total = int(matrix[i, i]), int(matrix[i].sum())
                writer.writerow([label, good, total, good / total])
    save_json(out / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments", type=Path, default=TASK_DIR / "experiments")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    out = args.output or args.experiments / "crop_only_tta_256"
    device = torch.device("cuda:0")
    train, valid, mapping = build_training_datasets(args.data_root, 0.1, 42, "crop_only",
                                                  check_test_classes=False, image_size=256)
    fingerprint = split_fingerprint(train, valid)
    models, hashes = [], {}
    for seed, run in MEMBERS.items():
        path = args.experiments / run / "checkpoints/best_model.pth"
        model, classes, cfg = load_trained_model(path, device, return_train_config=True)
        if (mapping != classes or cfg["split_sha256"] != fingerprint or cfg["seed"] != seed
                or cfg["image_size"] != 256 or cfg["augmentation"] != "crop_only"):
            raise ValueError(f"Incompatible model: {run}")
        hashes[run] = hashlib.sha256(path.read_bytes()).hexdigest()
        models.append(model)
    out.mkdir(parents=True, exist_ok=False)
    save_json(out / "protocol.json", dict(split_sha256=fingerprint, checkpoints=hashes,
              views=VIEWS, resize_short=288, crop=256, aggregation="equal mean softmax",
              selection="most validation hits, then fewer views"))
    # Keep the original validation indices, replacing only its deterministic transform.
    valid_data = valid.dataset.with_transform(None)
    valid_data.samples = tuple(valid.dataset.samples[i] for i in valid.indices)
    def relative_samples(ds):
        return [(path.relative_to(ds.split_dir), y) for path, y in ds.samples]

    comparison = evaluate(models, valid_data, relative_samples(valid_data), mapping,
                          list(VIEWS), out / "validation", device)
    winner = max(comparison, key=lambda k: (comparison[k]["correct"], -len(VIEWS[k])))
    save_json(out / "selection.json", {"winner": winner, "validation": comparison})
    test = BirdDataset(args.data_root / "val", class_to_idx=mapping)
    methods = ["center"] if winner == "center" else ["center", winner]
    final = evaluate(models, test, relative_samples(test), mapping, methods, out / "test", device)
    save_json(out / "summary.json", dict(winner=winner, validation=comparison, test=final))


if __name__ == "__main__":
    main()
