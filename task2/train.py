import csv
import fcntl
import hashlib
import json
import math
import os
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, WeightedRandomSampler

from .config import BEST_MODEL, ModelConfig, TrainConfig, training_parser
from .dataset import build_hard_sampling_datasets, build_training_datasets
from .models import CustomResNet18
from .utils import count_correct, resolve_device, save_checkpoint, save_json, save_training_curves, seed_everything


METRIC_FIELDS = (
    "epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy", "learning_rate",
    "epoch_seconds", "gpu_peak_allocated_mib", "gpu_peak_reserved_mib",
)


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, *, log_progress=False, log_first=False):
    model.train()
    loss_sum = torch.zeros((), device=device)
    correct = torch.zeros((), dtype=torch.long, device=device)
    previous = perf_counter()
    for batch_idx, (images, labels) in enumerate(loader, 1):
        batch_started = perf_counter()
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=scaler.is_enabled()):
            logits = model(images)
            loss = criterion(logits, labels)
        if not torch.isfinite(loss).item():
            raise FloatingPointError(f"Non-finite training loss on batch {batch_idx}: {loss.item()}")
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        loss_sum += loss.detach() * labels.size(0)
        correct += count_correct(logits.detach(), labels)
        if (log_first and batch_idx <= 5) or (log_progress and batch_idx % 100 == 0):
            batch_loss = loss.item()
            message = (f"Batch {batch_idx}/{len(loader)} | loss {batch_loss:.4f} | "
                       f"data wait {batch_started - previous:.3f}s | compute {perf_counter() - batch_started:.3f}s")
            if device.type == "cuda":
                message += f" | peak reserved {torch.cuda.max_memory_reserved(device) / 2**20:.0f} MiB"
            print(message, flush=True)
        previous = perf_counter()
    return loss_sum.item() / len(loader.dataset), correct.item() / len(loader.dataset)


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    loss_sum = torch.zeros((), device=device)
    correct = torch.zeros((), dtype=torch.long, device=device)
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        loss_sum += criterion(logits, labels) * labels.size(0)
        correct += count_correct(logits, labels)
    return loss_sum.item() / len(loader.dataset), correct.item() / len(loader.dataset)


@torch.no_grad()
def class_error_rates(model, loader, device, num_classes):
    model.eval()
    totals = torch.zeros(num_classes, dtype=torch.float64)
    errors = torch.zeros(num_classes, dtype=torch.float64)
    for images, labels in loader:
        pred = model(images.to(device, non_blocking=True)).argmax(1).cpu()
        labels = labels.cpu()
        totals += torch.bincount(labels, minlength=num_classes)
        errors += torch.bincount(labels[pred.ne(labels)], minlength=num_classes)
    return errors / totals.clamp_min(1)


def train(config: TrainConfig) -> None:
    experiment_dir = config.experiment_dir
    checkpoint_dir = experiment_dir / "checkpoints" if experiment_dir is not None else config.checkpoint_dir
    log_dir = experiment_dir / "logs" if experiment_dir is not None else config.log_dir
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    with (checkpoint_dir / ".train.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"A training process already owns {checkpoint_dir}") from exc
        run_training(config, checkpoint_dir, log_dir)


def publish_best_checkpoint(last_path: Path, best_path: Path) -> None:
    # The last checkpoint is atomically replaced each epoch, so the best link retains its own snapshot.
    link = best_path.with_suffix(".pending")
    link.unlink(missing_ok=True)
    try:
        os.link(last_path, link)
        link.replace(best_path)
    finally:
        link.unlink(missing_ok=True)


def split_fingerprint(training, internal_val) -> str:
    digest = hashlib.sha256()
    for subset in (training, internal_val):
        for index in subset.indices:
            path, label = subset.dataset.samples[index]
            digest.update(f"{label}\t{path.relative_to(subset.dataset.split_dir).as_posix()}\n".encode())
        digest.update(b"\0")
    return digest.hexdigest()


def resume_config_matches(saved: dict, current: dict) -> bool:
    """Allow a project move while preserving the run layout and training settings."""
    previous = saved.copy()
    # Before separate split seeds and hard sampling, these settings were implicit.
    previous.setdefault("split_seed", previous["seed"])
    previous.setdefault("hard_class_sampling", False)
    previous.setdefault("hard_sampling_warmup", 10)
    previous.setdefault("hard_mining_images", 0)
    if previous == current:
        return True

    old_data, new_data = Path(previous["data_root"]), Path(current["data_root"])
    if old_data.name != "data" or new_data.name != "data" or old_data == new_data:
        return False
    if not previous.get("experiment_dir") or not previous.get("split_sha256"):
        return False
    for key in ("data_root", "experiment_dir", "checkpoint_dir", "log_dir"):
        path = Path(previous[key])
        if not path.is_relative_to(old_data.parent):
            return False
        previous[key] = str(new_data.parent / path.relative_to(old_data.parent))
    return previous == current


def run_training(config: TrainConfig, checkpoint_dir: Path, log_dir: Path) -> None:
    started = perf_counter()
    experiment_dir = config.experiment_dir
    best_path = checkpoint_dir / BEST_MODEL.name
    last_path = checkpoint_dir / "last_checkpoint.pth"
    metrics_path = log_dir / ("metrics.csv" if experiment_dir is not None else "training.csv")
    config_path = experiment_dir / "config.json" if experiment_dir is not None else log_dir / "train_config.json"
    class_path = (experiment_dir if experiment_dir is not None else checkpoint_dir) / "class_to_idx.json"
    if config.resume:
        if not last_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {last_path}")
    else:
        existing = [p for p in (best_path, last_path, metrics_path, config_path, class_path) if p.exists()]
        if existing:
            raise FileExistsError(f"Existing run outputs: {existing}. Use --resume or a new output directory.")

    seed_everything(config.seed)
    device = resolve_device(config.device)
    if config.amp and device.type != "cuda":
        raise ValueError("--amp requires a CUDA device")

    if config.hard_class_sampling:
        training, mining_set, internal_val, class_to_idx = build_hard_sampling_datasets(
            config.data_root, config.val_fraction, config.split_seed, config.augmentation, config.image_size)
    else:
        training, internal_val, class_to_idx = build_training_datasets(
            config.data_root, config.val_fraction, config.split_seed, config.augmentation,
            check_test_classes=False, image_size=config.image_size)
        mining_set = None
    loader_options = {
        "batch_size": config.batch_size,
        "num_workers": config.num_workers,
        "pin_memory": device.type == "cuda",
    }
    train_generator = torch.Generator()
    val_generator = torch.Generator()
    sampler = None
    if config.hard_class_sampling:
        sampler = WeightedRandomSampler(torch.ones(len(training), dtype=torch.double), len(training), replacement=True, generator=train_generator)
        train_loader = DataLoader(training, sampler=sampler, **loader_options)
    else:
        train_loader = DataLoader(training, shuffle=True, generator=train_generator, **loader_options)
    val_loader = DataLoader(internal_val, generator=val_generator, **loader_options)
    mining_loader = DataLoader(mining_set, batch_size=config.batch_size, num_workers=config.num_workers,
                               pin_memory=device.type == "cuda") if mining_set is not None else None

    model_config = asdict(ModelConfig(gem=config.gem, cbam=config.cbam))
    # Retain exact config equality on resume for checkpoints predating each option.
    disabled_options = {key for key in ("gem", "cbam") if not model_config[key]}
    for key in disabled_options:
        model_config.pop(key)
    model = CustomResNet18(**model_config).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)
    optimizer = AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=config.epochs, eta_min=config.min_lr)
    scaler = torch.amp.GradScaler(device=device.type, enabled=config.amp)

    train_config = {
        key: str(value.resolve()) if isinstance(value, Path) else value
        for key, value in asdict(config).items() if key != "resume" and key not in disabled_options
    }
    train_config.update({
        "resolved_device": str(device), "image_size": config.image_size, "model_config": model_config,
        "checkpoint_dir": str(checkpoint_dir.resolve()), "log_dir": str(log_dir.resolve()),
        "train_images": len(training), "internal_val_images": len(internal_val),
        "hard_mining_images": len(mining_set) if mining_set is not None else 0,
        "split_sha256": split_fingerprint(training, internal_val), "optimizer": "AdamW",
        "scheduler": "CosineAnnealingLR", "scheduler_t_max": config.epochs,
    })
    history = []
    start_epoch = 1
    best_epoch = 0
    best_val_accuracy = -1.0
    previous_seconds = 0.0
    if config.resume:
        saved = torch.load(last_path, map_location="cpu", weights_only=True)
        if not resume_config_matches(saved["train_config"], train_config) or saved["class_to_idx"] != class_to_idx:
            raise ValueError("Resume requires the same training configuration, split and class mapping")
        model.load_state_dict(saved["model_state_dict"])
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        scheduler.load_state_dict(saved["scheduler_state_dict"])
        scaler.load_state_dict(saved["scaler_state_dict"])
        history = saved["history"]
        start_epoch = saved["epoch"] + 1
        best_epoch = saved["best_epoch"]
        best_val_accuracy = saved["best_val_accuracy"]
        previous_seconds = saved["elapsed_seconds"]
        if [row["epoch"] for row in history] != list(range(1, start_epoch)):
            raise ValueError("Checkpoint metrics are inconsistent with the saved epoch")
        if saved["epoch"] == best_epoch:
            publish_best_checkpoint(last_path, best_path)
        elif not best_path.is_file():
            raise FileNotFoundError(f"Best checkpoint for epoch {best_epoch} is missing: {best_path}")
        del saved
        print(f"Resuming at epoch {start_epoch} from {last_path}", flush=True)

    save_json(config_path, train_config)
    save_json(class_path, class_to_idx)
    if config.cbam:
        print("CBAM enabled in both blocks of stages 3 and 4", flush=True)
    if config.gem:
        print(f"GeM pooling | learnable p = {model.head[0].p.item():.6f}", flush=True)
    print(f"Training images: {len(training)} | Internal validation images: {len(internal_val)} | "
          f"Device: {device} | Augmentation: {config.augmentation} | Batch size: {config.batch_size} | AMP: {config.amp}",
          flush=True)

    # Rebuild committed rows on resume in case the process stopped between checkpointing and appending the CSV.
    with metrics_path.open("w", encoding="utf-8", newline="") as log:
        writer = csv.DictWriter(log, fieldnames=METRIC_FIELDS)
        writer.writeheader()
        writer.writerows(history)
        log.flush()
        for epoch in range(start_epoch, config.epochs + 1):
            # Workers are recreated each epoch and seeded independently of prior epochs.
            epoch_seed = (config.seed + 2 * epoch) % 2**63
            seed_everything(epoch_seed)
            train_generator.manual_seed(epoch_seed)
            val_generator.manual_seed(epoch_seed + 1)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            epoch_started = perf_counter()
            learning_rate = optimizer.param_groups[0]["lr"]
            train_loss, train_accuracy = train_one_epoch(
                model, train_loader, criterion, optimizer, scaler, device,
                log_progress=True, log_first=(epoch == 1),
            )
            val_loss, val_accuracy = validate(model, val_loader, criterion, device)
            if sampler is not None and epoch == config.hard_sampling_warmup:
                error_rates = class_error_rates(model, mining_loader, device, len(class_to_idx))
                # Mild, capped class multipliers: 1.0–1.5 based only on the mining split.
                class_weights = 1.0 + 0.5 * error_rates
                sample_labels = torch.tensor([training.dataset.samples[i][1] for i in training.indices])
                sampler.weights = class_weights[sample_labels].double()
                save_json(log_dir / "hard_class_weights.json", {
                    name: {"error_rate": float(error_rates[index]), "sampling_weight": float(class_weights[index])}
                    for name, index in class_to_idx.items()
                })
                print(f"Hard-class sampling enabled after epoch {epoch}; class multipliers range "
                      f"{sampler.weights.min():.3f}–{sampler.weights.max():.3f}", flush=True)
            if not math.isfinite(val_loss):
                raise FloatingPointError(f"Non-finite validation loss after epoch {epoch}: {val_loss}")
            scheduler.step()

            row = {
                "epoch": epoch, "train_loss": train_loss, "train_accuracy": train_accuracy,
                "val_loss": val_loss, "val_accuracy": val_accuracy, "learning_rate": learning_rate,
                "epoch_seconds": perf_counter() - epoch_started,
                "gpu_peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0.0,
                "gpu_peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20 if device.type == "cuda" else 0.0,
            }
            history.append(row)
            improved = val_accuracy > best_val_accuracy
            if improved:
                best_val_accuracy = val_accuracy
                best_epoch = epoch
            save_checkpoint(last_path, {
                "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(), "scaler_state_dict": scaler.state_dict(),
                "epoch": epoch, "best_epoch": best_epoch, "best_val_accuracy": best_val_accuracy,
                "class_to_idx": class_to_idx, "model_config": model_config, "train_config": train_config,
                "seed": config.seed, "history": history, "elapsed_seconds": previous_seconds + perf_counter() - started,
            })
            if improved:
                publish_best_checkpoint(last_path, best_path)
            writer.writerow(row)
            log.flush()
            os.fsync(log.fileno())
            if config.gem:
                print(f"GeM epoch {epoch} | p = {model.head[0].p.item():.6f}", flush=True)
            print(
                f"Epoch {epoch}/{config.epochs} | train loss {train_loss:.4f} acc {train_accuracy:.2%} | "
                f"val loss {val_loss:.4f} acc {val_accuracy:.2%} | lr {learning_rate:.3g} | "
                f"{row['epoch_seconds']:.1f}s | peak reserved {row['gpu_peak_reserved_mib']:.0f} MiB",
                flush=True,
            )

    if experiment_dir is not None:
        save_training_curves(history, experiment_dir / "results")
    print(f"Training complete | best internal validation accuracy {best_val_accuracy:.2%} at epoch {best_epoch} | "
          f"elapsed {previous_seconds + perf_counter() - started:.1f}s | best checkpoint {best_path}", flush=True)


def main() -> None:
    parser = training_parser()
    config = TrainConfig(**vars(parser.parse_args()))
    if config.epochs < 1 or config.batch_size < 1 or config.num_workers < 0 or config.image_size < 1:
        parser.error("epochs, batch size and image size must be positive; workers cannot be negative")
    if not 0 <= config.min_lr <= config.lr or config.lr <= 0 or config.weight_decay < 0:
        parser.error("require 0 <= min-lr <= lr, lr > 0 and weight-decay >= 0")
    if not 0 <= config.label_smoothing <= 1 or not 0 < config.val_fraction < 1:
        parser.error("require label-smoothing in [0, 1] and val-fraction in (0, 1)")
    if not 0 <= config.seed < 2**63:
        parser.error("seed must be in [0, 2**63)")
    if config.hard_class_sampling and not 1 <= config.hard_sampling_warmup < config.epochs:
        parser.error("hard-sampling-warmup must be at least 1 and less than epochs")
    train(config)


if __name__ == "__main__":
    main()
