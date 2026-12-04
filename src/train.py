"""Train AgriVision MobileNetV2 using the project's existing dataset split helper."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from agrivision.dataset import build_datasets, make_dataloaders
from agrivision.model import DEFAULT_IMAGE_SIZE, NUM_CLASSES, create_model


DEFAULT_DATASET_ROOT = PROJECT_ROOT / "data" / "tomato"
DEFAULT_CHECKPOINT = PROJECT_ROOT / "models" / "best_model.pth"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "models"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--history", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=5, help="Number of epochs to run (default: 5).")
    parser.add_argument("--batch-size", type=int, default=16, help="Use 8 if the GPU runs out of memory.")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--resume", action="store_true", help="Resume a compatible checkpoint and optimizer state.")
    return parser.parse_args()


def _validate_dataset_layout(dataset_root: Path) -> None:
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset root does not exist: {dataset_root}")
    split_names = {"train", "training", "val", "valid", "validation", "test", "testing"}
    top_level_dirs = [path for path in dataset_root.iterdir() if path.is_dir()]
    split_dirs = [path.name for path in top_level_dirs if path.name.lower() in split_names]
    if split_dirs:
        raise ValueError(
            "This pipeline expects one folder per class at the dataset root, but found split folders: "
            + ", ".join(sorted(split_dirs))
            + ". Use the project's inspected class-folder layout or explicitly prepare a split-aware loader."
        )
    nested_dirs = [
        child for class_dir in top_level_dirs for child in class_dir.rglob("*") if child.is_dir()
    ]
    if nested_dirs:
        raise ValueError(
            "Nested directories were found inside class folders; refusing to risk including a hidden test split. "
            f"Example: {nested_dirs[0]}"
        )


def _atomic_json_save(data: dict, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = destination.with_name(destination.name + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)
        file.write("\n")
    os.replace(temporary_path, destination)


def _atomic_checkpoint_save(data: dict, destination: Path, torch) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = destination.with_name(destination.name + ".tmp")
    torch.save(data, temporary_path)
    os.replace(temporary_path, destination)


def _build_dataset_manifest(train_dataset, validation_dataset, dataset_root: Path) -> dict:
    """Fingerprint every image used in the development train/validation split."""
    entries: dict[str, dict] = {}
    for subset in (train_dataset, validation_dataset):
        for index in subset.indices:
            image_path, label = subset.dataset.samples[index]
            resolved_path = Path(image_path).resolve()
            relative_path = resolved_path.relative_to(dataset_root).as_posix()
            digest = hashlib.sha256()
            with resolved_path.open("rb") as image_file:
                for chunk in iter(lambda: image_file.read(1024 * 1024), b""):
                    digest.update(chunk)
            if relative_path in entries:
                raise RuntimeError(f"Image appeared more than once in the train/validation split: {relative_path}")
            entries[relative_path] = {"class_index": int(label), "sha256": digest.hexdigest()}
    return {"algorithm": "sha256", "images": dict(sorted(entries.items()))}


def _run_epoch(model, loader, criterion, device, optimizer=None):
    """Run one training epoch when an optimizer is supplied, otherwise validate."""
    import torch

    training = optimizer is not None
    if training:
        model.train()
        # Keep frozen feature-extractor BatchNorm running statistics unchanged.
        model.features.eval()
    else:
        model.eval()

    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_examples += batch_size

    if total_examples == 0:
        raise ValueError("A data loader produced no images.")
    return total_loss / total_examples, total_correct / total_examples


def train(args: argparse.Namespace) -> dict:
    try:
        import torch
        import torchvision  # noqa: F401 - fail early with a clear dependency message
    except ImportError as exc:
        raise RuntimeError(
            "Training requires PyTorch and torchvision. Install a compatible PyTorch build, "
            "then install the remaining packages from requirements.txt."
        ) from exc

    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        raise ValueError("Epochs, batch size, and learning rate must be positive.")
    dataset_root = args.dataset_root.resolve()
    output_dir = args.output_dir.resolve()
    checkpoint_path = (args.checkpoint or output_dir / "best_model.pth").resolve()
    history_path = (args.history or output_dir / "training_history.json").resolve()
    _validate_dataset_layout(dataset_root)

    if checkpoint_path.exists() and not args.resume:
        raise FileExistsError(
            f"Checkpoint already exists: {checkpoint_path}. Refusing to overwrite it. "
            "Use --resume for a compatible training checkpoint or choose a new --checkpoint path."
        )
    if args.resume and not checkpoint_path.is_file():
        raise FileNotFoundError(f"Cannot resume: checkpoint does not exist: {checkpoint_path}")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false.")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )

    train_dataset, validation_dataset, classes = build_datasets(
        dataset_root,
        seed=args.seed,
        image_size=DEFAULT_IMAGE_SIZE,
    )
    if len(classes) != NUM_CLASSES:
        raise ValueError(f"Expected exactly {NUM_CLASSES} classes, found {len(classes)}: {classes}")
    class_to_idx = {class_name: index for index, class_name in enumerate(classes)}
    dataset_manifest = _build_dataset_manifest(train_dataset, validation_dataset, dataset_root)
    train_loader, validation_loader = make_dataloaders(
        train_dataset,
        validation_dataset,
        batch_size=args.batch_size,
        num_workers=0,
        seed=args.seed,
    )

    model_config = {
        "architecture": "mobilenet_v2",
        "num_classes": NUM_CLASSES,
        "image_size": DEFAULT_IMAGE_SIZE,
        "pretrained_weights": "MobileNet_V2_Weights.DEFAULT",
        "frozen_feature_extractor": True,
    }
    model = create_model(pretrained=not args.resume, freeze_features=True).to(device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.learning_rate,
    )

    start_epoch = 0
    best_accuracy = -1.0
    best_loss = float("inf")
    history: list[dict] = []
    if args.resume:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        required = {
            "model_state_dict", "optimizer_state_dict", "class_to_idx", "model_config", "history", "epoch",
            "best_validation_accuracy", "best_validation_loss", "dataset_manifest",
        }
        if not isinstance(checkpoint, dict) or not required.issubset(checkpoint):
            raise ValueError("Checkpoint is not resumable: missing model, optimizer, mapping, configuration, or history data.")
        if (
            checkpoint["class_to_idx"] != class_to_idx
            or checkpoint["model_config"] != model_config
            or checkpoint["dataset_manifest"] != dataset_manifest
        ):
            raise ValueError("Checkpoint dataset manifest, class mapping, or model configuration does not match this data/model.")
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        for group in optimizer.param_groups:
            group["lr"] = args.learning_rate
        start_epoch = int(checkpoint["epoch"])
        best_accuracy = float(checkpoint["best_validation_accuracy"])
        best_loss = float(checkpoint["best_validation_loss"])
        history = checkpoint["history"]
        # The JSON log may contain epochs after the best checkpoint was last
        # updated. Keep those records instead of truncating the run history.
        if history_path.is_file():
            with history_path.open("r", encoding="utf-8") as file:
                saved_history = json.load(file)
            if saved_history.get("class_to_idx") != class_to_idx:
                raise ValueError("Existing history class mapping does not match the resume checkpoint.")
            saved_epochs = saved_history.get("epochs")
            if not isinstance(saved_epochs, list):
                raise ValueError("Existing training history has an invalid format.")
            history = saved_epochs
            if history:
                start_epoch = max(start_epoch, max(int(record["epoch"]) for record in history))

    print(f"Dataset: {dataset_root}")
    print(f"Classes and indices: {class_to_idx}")
    print(f"Training images: {len(train_dataset)}; validation images: {len(validation_dataset)}")
    print("Test split: recorded in the frozen manifest; test images are not loaded or used.")
    print(f"Device: {device}; batch size: {args.batch_size}; learning rate: {args.learning_rate}; epochs: {args.epochs}")

    for epoch_index in range(start_epoch, start_epoch + args.epochs):
        epoch_start = time.perf_counter()
        try:
            train_loss, _ = _run_epoch(model, train_loader, criterion, device, optimizer)
            validation_loss, validation_accuracy = _run_epoch(
                model, validation_loader, criterion, device
            )
        except RuntimeError as exc:
            if device.type == "cuda" and "out of memory" in str(exc).lower():
                torch.cuda.empty_cache()
                raise RuntimeError(
                    f"CUDA ran out of memory with batch size {args.batch_size}. Retry with --batch-size 8."
                ) from exc
            raise

        is_best = validation_accuracy > best_accuracy or (
            validation_accuracy == best_accuracy and validation_loss < best_loss
        )
        if is_best:
            best_accuracy = validation_accuracy
            best_loss = validation_loss

        epoch_record = {
            "epoch": epoch_index + 1,
            "training_loss": train_loss,
            "validation_loss": validation_loss,
            "validation_accuracy": validation_accuracy,
            "best_checkpoint_updated": is_best,
            "duration_seconds": time.perf_counter() - epoch_start,
        }
        history.append(epoch_record)
        checkpoint_data = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "class_to_idx": class_to_idx,
            "dataset_manifest": dataset_manifest,
            "model_config": model_config,
            "training_config": {
                "dataset_root": str(dataset_root),
                "split_manifest": str(dataset_root.parent / "splits.json"),
                "split_fractions": {"train": 0.70, "validation": 0.15, "test": 0.15},
                "seed": args.seed,
                "batch_size": args.batch_size,
                "learning_rate": args.learning_rate,
            },
            "epoch": epoch_index + 1,
            "best_validation_accuracy": best_accuracy,
            "best_validation_loss": best_loss,
            "history": history,
        }
        if is_best:
            _atomic_checkpoint_save(checkpoint_data, checkpoint_path, torch)
        _atomic_json_save({"epochs": history, "class_to_idx": class_to_idx, "model_config": model_config}, history_path)
        print(
            f"Epoch {epoch_index + 1}/{start_epoch + args.epochs} | "
            f"train loss {train_loss:.4f} | val loss {validation_loss:.4f} | "
            f"val accuracy {validation_accuracy:.2%} | best updated: {is_best}"
        )

    return {
        "checkpoint": checkpoint_path,
        "history": history_path,
        "best_validation_accuracy": best_accuracy,
        "best_validation_loss": best_loss,
        "class_to_idx": class_to_idx,
        "device": str(device),
    }


def main() -> None:
    args = parse_args()
    try:
        result = train(args)
    except (FileNotFoundError, FileExistsError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"Training stopped: {exc}") from exc
    print(f"Best checkpoint: {result['checkpoint']}")
    print(f"Training history: {result['history']}")
    print(f"Best validation accuracy: {result['best_validation_accuracy']:.2%}")


if __name__ == "__main__":
    main()
