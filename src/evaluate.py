"""Evaluate a trained AgriVision checkpoint on a separate, held-out test set."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from agrivision.dataset import SUPPORTED_IMAGE_FORMATS, load_rgb, make_transforms, inspect_dataset
from agrivision.model import DEFAULT_IMAGE_SIZE, NUM_CLASSES, create_model


DEFAULT_CHECKPOINT = PROJECT_ROOT / "models" / "best_model.pth"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--test-root", type=Path, required=True,
        help="Held-out test folder with one immediate subfolder per class.",
    )
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as image_file:
        for chunk in iter(lambda: image_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_test_isolation(test_root: Path, checkpoint: dict) -> dict:
    """Require a complete test set with no path/content overlap with development data."""
    if "dataset_manifest" not in checkpoint:
        raise ValueError(
            "Checkpoint has no train/validation file manifest, so test-set independence cannot be verified. "
            "Retrain with the current src/train.py before evaluation."
        )
    manifest = checkpoint["dataset_manifest"]
    if not isinstance(manifest, dict) or manifest.get("algorithm") != "sha256" or not isinstance(manifest.get("images"), dict):
        raise ValueError("Checkpoint dataset manifest is missing or invalid.")
    if not manifest["images"] or any(
        not isinstance(relative_path, str)
        or not isinstance(entry, dict)
        or not isinstance(entry.get("sha256"), str)
        or len(entry["sha256"]) != 64
        for relative_path, entry in manifest["images"].items()
    ):
        raise ValueError("Checkpoint dataset manifest contains invalid image hashes.")
    development_hashes = {entry["sha256"] for entry in manifest["images"].values()}

    training_root = checkpoint.get("training_config", {}).get("dataset_root")
    if not training_root:
        raise ValueError("Checkpoint does not record the development dataset location.")
    training_root = Path(training_root).resolve()
    if test_root == training_root or training_root in test_root.parents:
        raise ValueError("Test directory is inside the training/validation dataset tree; refusing evaluation.")

    inspection = inspect_dataset(test_root)
    if inspection.unreadable_files:
        raise ValueError(
            f"Test dataset contains {len(inspection.unreadable_files)} unreadable image(s); "
            f"example: {inspection.unreadable_files[0]}"
        )
    if inspection.unsupported_files:
        raise ValueError(
            f"Test dataset contains {len(inspection.unsupported_files)} unsupported file(s); "
            f"example: {inspection.unsupported_files[0]}"
        )

    test_hashes: set[str] = set()
    for class_dir in sorted(path for path in test_root.iterdir() if path.is_dir()):
        for image_path in class_dir.rglob("*"):
            if image_path.is_file() and image_path.suffix.lower() in SUPPORTED_IMAGE_FORMATS:
                test_hashes.add(_file_sha256(image_path))
    overlap = test_hashes & development_hashes
    if overlap:
        raise ValueError(
            f"Found {len(overlap)} image content hash(es) shared with training/validation data; "
            "test set is not independent."
        )

    return {
        "training_validation_image_count": len(manifest["images"]),
        "test_unique_content_count": len(test_hashes),
        "overlapping_content_count": 0,
    }


def _validate_checkpoint(checkpoint: object) -> tuple[dict[str, int], dict]:
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must contain a weights-only dictionary.")
    required = {"model_state_dict", "class_to_idx", "model_config", "training_config", "dataset_manifest"}
    if not required.issubset(checkpoint):
        raise ValueError(f"Checkpoint is missing required evaluation metadata: {sorted(required - set(checkpoint))}")
    if not isinstance(checkpoint["training_config"], dict):
        raise ValueError("Checkpoint training configuration is invalid.")

    class_to_idx = checkpoint["class_to_idx"]
    if not isinstance(class_to_idx, dict) or len(class_to_idx) != NUM_CLASSES:
        raise ValueError(f"Checkpoint must contain exactly {NUM_CLASSES} class mappings.")
    if any(not isinstance(name, str) for name in class_to_idx):
        raise ValueError("Checkpoint class names must be strings.")
    if any(type(index) is not int for index in class_to_idx.values()) or set(class_to_idx.values()) != set(range(NUM_CLASSES)):
        raise ValueError("Checkpoint class indices must be unique integers from 0 through 3.")

    expected_config = {
        "architecture": "mobilenet_v2",
        "num_classes": NUM_CLASSES,
        "image_size": DEFAULT_IMAGE_SIZE,
        "pretrained_weights": "MobileNet_V2_Weights.DEFAULT",
        "frozen_feature_extractor": True,
    }
    if checkpoint["model_config"] != expected_config:
        raise ValueError(f"Unsupported or mismatched model configuration: {checkpoint['model_config']}")
    return class_to_idx, checkpoint["model_config"]


def _atomic_json_save(value: dict, destination: Path) -> None:
    temporary = destination.with_name(destination.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(value, file, indent=2)
        file.write("\n")
    os.replace(temporary, destination)


def _save_confusion_matrix(matrix, class_names: list[str], destination: Path) -> None:
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(8, 7))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis, label="Number of images")
    axis.set(
        xticks=range(len(class_names)),
        yticks=range(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted class",
        ylabel="True class",
        title="AgriVision held-out test confusion matrix",
    )
    plt.setp(axis.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column, row, f"{matrix[row, column]:,}",
                ha="center", va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )
    figure.tight_layout()
    temporary = destination.with_name(destination.stem + ".tmp.png")
    figure.savefig(temporary, format="png", dpi=160)
    plt.close(figure)
    os.replace(temporary, destination)


def evaluate(args: argparse.Namespace) -> dict:
    checkpoint_path = args.checkpoint.resolve()
    test_root = args.test_root.resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Trained checkpoint not found: {checkpoint_path}")
    if not test_root.is_dir():
        raise FileNotFoundError(f"Held-out test dataset folder not found: {test_root}")
    if args.batch_size < 1:
        raise ValueError("Batch size must be positive.")

    try:
        import torch
        import matplotlib.pyplot  # noqa: F401 - check before creating result files
        from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
        from torchvision import datasets
        from torch.utils.data import DataLoader
    except ImportError as exc:
        raise RuntimeError("Evaluation requires PyTorch, torchvision, scikit-learn, and matplotlib.") from exc

    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(f"Could not safely load checkpoint '{checkpoint_path}': {exc}") from exc
    class_to_idx, model_config = _validate_checkpoint(checkpoint)
    isolation = _check_test_isolation(test_root, checkpoint)

    _, evaluation_transform = make_transforms(model_config["image_size"])
    test_dataset = datasets.ImageFolder(
        str(test_root), transform=evaluation_transform, loader=load_rgb
    )
    if test_dataset.class_to_idx != class_to_idx:
        raise ValueError(
            "Test class-to-index mapping does not match the saved checkpoint mapping. "
            f"Checkpoint: {class_to_idx}; test dataset: {test_dataset.class_to_idx}"
        )
    missing_classes = [name for name, count in inspect_dataset(test_root).class_counts.items() if count == 0]
    if missing_classes or set(test_dataset.classes) != set(class_to_idx):
        raise ValueError(f"Every checkpoint class must have test images; missing or empty classes: {missing_classes}")

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false.")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    model = create_model(pretrained=False, freeze_features=False)
    try:
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    except (RuntimeError, TypeError) as exc:
        raise ValueError(f"Checkpoint weights do not match the saved MobileNetV2 configuration: {exc}") from exc
    model.to(device)
    model.eval()

    loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    true_labels: list[int] = []
    predicted_labels: list[int] = []
    with torch.inference_mode():
        for images, labels in loader:
            logits = model(images.to(device))
            if logits.ndim != 2 or logits.shape[1] != NUM_CLASSES:
                raise ValueError(f"Model returned unexpected output shape: {tuple(logits.shape)}")
            if not torch.isfinite(logits).all().item():
                raise ValueError("Model returned non-finite logits; evaluation was stopped.")
            predictions = logits.argmax(dim=1).cpu().tolist()
            predicted_labels.extend(int(value) for value in predictions)
            true_labels.extend(int(value) for value in labels.tolist())

    class_names = [name for name, _ in sorted(class_to_idx.items(), key=lambda item: item[1])]
    label_indices = list(range(NUM_CLASSES))
    if len(true_labels) != len(test_dataset) or len(predicted_labels) != len(test_dataset):
        raise RuntimeError("Evaluated prediction count does not match test dataset size.")
    report = classification_report(
        true_labels,
        predicted_labels,
        labels=label_indices,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(true_labels, predicted_labels, labels=label_indices)
    accuracy = float(accuracy_score(true_labels, predicted_labels))
    per_class = {
        name: {
            "precision": report[name]["precision"],
            "recall": report[name]["recall"],
            "f1_score": report[name]["f1-score"],
            "support": int(report[name]["support"]),
        }
        for name in class_names
    }
    metrics = {
        "checkpoint": str(checkpoint_path),
        "test_dataset": str(test_root),
        "device": str(device),
        "number_of_test_images": len(true_labels),
        "class_to_idx": class_to_idx,
        "accuracy": accuracy,
        "macro_f1_score": float(report["macro avg"]["f1-score"]),
        "weighted_f1_score": float(report["weighted avg"]["f1-score"]),
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_class_order": class_names,
        "isolation_check": isolation,
    }

    results_dir = args.results_dir.resolve()
    results_dir.mkdir(parents=True, exist_ok=True)
    _atomic_json_save(
        {
            "checkpoint": str(checkpoint_path),
            "test_dataset": str(test_root),
            "number_of_test_images": len(true_labels),
            "class_to_idx": class_to_idx,
            "class_order": class_names,
            "classification_report": report,
        },
        results_dir / "classification_report.json",
    )
    _atomic_json_save(metrics, results_dir / "evaluation_metrics.json")
    _save_confusion_matrix(matrix, class_names, results_dir / "confusion_matrix.png")
    return metrics


def main() -> None:
    args = parse_args()
    try:
        metrics = evaluate(args)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"Evaluation stopped: {exc}") from exc
    print(f"Evaluated {metrics['number_of_test_images']} held-out test images on {metrics['device']}.")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro F1: {metrics['macro_f1_score']:.4f}")
    print(f"Weighted F1: {metrics['weighted_f1_score']:.4f}")
    print(f"Results: {args.results_dir.resolve()}")
    print("These benchmark results do not establish real-world agricultural diagnostic accuracy.")


if __name__ == "__main__":
    main()
