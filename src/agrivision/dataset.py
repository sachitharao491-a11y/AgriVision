"""Dataset inspection, splitting, and image transforms for AgriVision.

Expected layout (class names are discovered from folder names)::

    dataset_root/
        Tomato___healthy/*.jpg
        Tomato___Early_blight/*.png

No model training or network access happens in this module.
"""

from __future__ import annotations

import random
import json
import hashlib
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from PIL import Image


SUPPORTED_IMAGE_FORMATS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"})
MOBILENETV2_IMAGE_SIZE = 224
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class DatasetInspection:
    """Summary of supported images, unsupported files, and unreadable images."""

    class_counts: dict[str, int]
    unsupported_files: tuple[Path, ...]
    unreadable_files: tuple[Path, ...]

    @property
    def total_images(self) -> int:
        return sum(self.class_counts.values())


def inspect_dataset(root: str | Path) -> DatasetInspection:
    """Inspect immediate class folders; counts include readable images only."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")

    counts: dict[str, int] = {}
    unsupported: list[Path] = []
    unreadable: list[Path] = []
    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        count = 0
        for path in sorted(class_dir.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix.lower() not in SUPPORTED_IMAGE_FORMATS:
                unsupported.append(path)
                continue
            try:
                with Image.open(path) as image:
                    image.verify()
                count += 1
            except (OSError, ValueError):
                unreadable.append(path)
        counts[class_dir.name] = count
    return DatasetInspection(counts, tuple(unsupported), tuple(unreadable))


def print_class_distribution(inspection: DatasetInspection) -> None:
    """Print image counts and each class's share of the readable total."""
    total = inspection.total_images
    print(f"Readable images: {total}")
    for name, count in sorted(inspection.class_counts.items()):
        share = (100 * count / total) if total else 0.0
        print(f"{name}: {count} ({share:.1f}%)")
    print(f"Unsupported files: {len(inspection.unsupported_files)}")
    print(f"Unreadable images: {len(inspection.unreadable_files)}")


def make_transforms(image_size: int = MOBILENETV2_IMAGE_SIZE):
    """Return augmentation for training and deterministic preprocessing for validation."""
    from torchvision import transforms
    normalize = transforms.Normalize(_IMAGENET_MEAN, _IMAGENET_STD)
    train_transform = transforms.Compose([
        transforms.Resize(image_size + 32),
        transforms.RandomResizedCrop(image_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])
    validation_transform = transforms.Compose([
        transforms.Resize(image_size + 32),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        normalize,
    ])
    return train_transform, validation_transform


def load_rgb(path: str) -> Image.Image:
    """Open an image and convert grayscale, palette, or other modes to RGB."""
    with Image.open(path) as image:
        return image.convert("RGB")


def split_indices(
    targets: Sequence[int], validation_fraction: float = 0.2, seed: int = 42
) -> tuple[list[int], list[int]]:
    """Make deterministic, per-class (stratified) train/validation indices.

    Classes with one sample stay in training. For larger classes, validation gets
    at least one sample while leaving at least one for training.
    """
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    by_class: dict[int, list[int]] = {}
    for index, label in enumerate(targets):
        by_class.setdefault(int(label), []).append(index)
    rng = random.Random(seed)
    train: list[int] = []
    validation: list[int] = []
    for indices in by_class.values():
        rng.shuffle(indices)
        n_validation = 0 if len(indices) < 2 else min(len(indices) - 1, max(1, round(len(indices) * validation_fraction)))
        validation.extend(indices[:n_validation])
        train.extend(indices[n_validation:])
    rng.shuffle(train)
    rng.shuffle(validation)
    return train, validation


def load_or_create_split_manifest(
    root: str | Path,
    manifest_path: str | Path | None = None,
    *,
    seed: int = 42,
) -> dict:
    """Load a frozen stratified 70/15/15 split or create it once.

    The manifest records every image path. If files are later added or removed,
    training stops instead of silently changing which images belong to test.
    Test image contents are never opened by the training loader.
    """
    root = Path(root).resolve()
    manifest_path = Path(manifest_path) if manifest_path else root.parent / "splits.json"
    # Match torchvision.datasets.ImageFolder's sorted string ordering exactly.
    class_dirs = sorted(
        (path for path in root.iterdir() if path.is_dir()),
        key=lambda path: path.name,
    )
    classes = [path.name for path in class_dirs]
    class_to_idx = {name: index for index, name in enumerate(classes)}
    if not class_to_idx:
        raise ValueError(f"No class folders found in dataset: {root}")

    files_by_class: dict[str, list[str]] = {}
    for class_dir in class_dirs:
        files_by_class[class_dir.name] = [
            path.relative_to(root).as_posix()
            for path in sorted(class_dir.rglob("*"))
            if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_FORMATS
        ]
    current_files = {relative for files in files_by_class.values() for relative in files}

    if manifest_path.is_file():
        try:
            with manifest_path.open("r", encoding="utf-8") as file:
                manifest = json.load(file)
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Could not read split manifest {manifest_path}: {exc}") from exc
        if not isinstance(manifest, dict) or manifest.get("class_to_idx") != class_to_idx:
            raise ValueError("Split manifest class mapping does not match the dataset.")
        splits = manifest.get("splits")
        expected_splits = {"train", "validation", "test"}
        if not isinstance(splits, dict) or set(splits) != expected_splits:
            raise ValueError("Split manifest must contain train, validation, and test file lists.")
        if any(
            not isinstance(values, list) or any(not isinstance(path, str) for path in values)
            for values in splits.values()
        ):
            raise ValueError("Split manifest contains invalid file lists.")
        flattened = [path for values in splits.values() for path in values]
        if len(flattened) != len(set(flattened)) or set(flattened) != current_files:
            raise ValueError(
                "Dataset files differ from the frozen split manifest. Review the change and explicitly remove "
                "or update the manifest before training."
            )
        for split_name, file_list in splits.items():
            present_classes = {Path(relative).parts[0] for relative in file_list}
            if present_classes != set(classes):
                raise ValueError(f"Every class must appear in the {split_name} split.")
        fractions = manifest.get("fractions")
        expected_fractions = {"train": 0.70, "validation": 0.15, "test": 0.15}
        if fractions != expected_fractions:
            raise ValueError(f"Split manifest fractions must be {expected_fractions}.")
        counts_by_split_class = {
            split_name: Counter(Path(relative).parts[0] for relative in file_list)
            for split_name, file_list in splits.items()
        }
        for class_name, class_files in files_by_class.items():
            expected_counts = _stratified_split_counts(len(class_files))
            actual_counts = {
                split_name: counts_by_split_class[split_name].get(class_name, 0)
                for split_name in expected_splits
            }
            if actual_counts != expected_counts:
                raise ValueError(
                    f"Split counts for {class_name!r} do not match the recorded stratified fractions."
                )
        return manifest

    rng = random.Random(seed)
    split_files: dict[str, list[str]] = {"train": [], "validation": [], "test": []}
    for class_name, files in files_by_class.items():
        if len(files) < 3:
            raise ValueError(f"Class {class_name!r} needs at least 3 images for train/validation/test splits.")
        shuffled = list(files)
        rng.shuffle(shuffled)
        counts = _stratified_split_counts(len(shuffled))
        n_train = counts["train"]
        n_validation = counts["validation"]
        split_files["train"].extend(shuffled[:n_train])
        split_files["validation"].extend(shuffled[n_train:n_train + n_validation])
        split_files["test"].extend(shuffled[n_train + n_validation:])
    for file_list in split_files.values():
        file_list.sort()

    manifest = {
        "format_version": 1,
        "seed": seed,
        "fractions": {"train": 0.70, "validation": 0.15, "test": 0.15},
        "class_to_idx": class_to_idx,
        "splits": split_files,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = manifest_path.with_name(manifest_path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)
        file.write("\n")
    os.replace(temporary, manifest_path)
    return manifest


def _stratified_split_counts(sample_count: int) -> dict[str, int]:
    """Return per-class counts using the frozen 70/15/15 rounding policy."""
    if sample_count < 3:
        raise ValueError("Each class needs at least 3 images for train/validation/test splits.")
    n_train = max(1, round(sample_count * 0.70))
    n_validation = max(1, round(sample_count * 0.15))
    if n_train + n_validation >= sample_count:
        n_train = sample_count - 2
        n_validation = 1
    return {
        "train": n_train,
        "validation": n_validation,
        "test": sample_count - n_train - n_validation,
    }


def _load_split_file_paths(split_manifest_path: str | Path) -> list[str]:
    try:
        with Path(split_manifest_path).open("r", encoding="utf-8") as file:
            manifest = json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read split manifest {split_manifest_path}: {exc}") from exc
    splits = manifest.get("splits") if isinstance(manifest, dict) else None
    if not isinstance(splits, dict) or set(splits) != {"train", "validation", "test"}:
        raise ValueError("Split manifest must contain train, validation, and test file lists.")
    if any(
        not isinstance(paths, list) or any(not isinstance(path, str) for path in paths)
        for paths in splits.values()
    ):
        raise ValueError("Split manifest contains invalid file lists.")
    paths = [path for split_paths in splits.values() for path in split_paths]
    if len(paths) != len(set(paths)):
        raise ValueError("Split manifest assigns a file to more than one split.")
    return sorted(paths)


def create_split_hashes(
    dataset_root: str | Path,
    split_manifest_path: str | Path,
    hashes_path: str | Path,
) -> dict:
    """Create a SHA-256 manifest for every file listed in the frozen split."""
    root = Path(dataset_root).resolve()
    hashes: dict[str, str] = {}
    for relative_path in _load_split_file_paths(split_manifest_path):
        path = (root / relative_path).resolve()
        if root not in path.parents:
            raise ValueError(f"Split path escapes the dataset directory: {relative_path}")
        if not path.is_file():
            raise FileNotFoundError(f"Split file is missing: {relative_path}")
        digest = hashlib.sha256()
        with path.open("rb") as image_file:
            for chunk in iter(lambda: image_file.read(1024 * 1024), b""):
                digest.update(chunk)
        hashes[relative_path] = digest.hexdigest()

    result = {"algorithm": "sha256", "files": hashes}
    destination = Path(hashes_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
        file.write("\n")
    os.replace(temporary, destination)
    return result


def verify_split_hashes(
    dataset_root: str | Path,
    split_manifest_path: str | Path,
    hashes_path: str | Path,
) -> dict[str, list[str] | bool]:
    """Recompute split-file hashes and report missing or changed paths.

    Intended for evaluation/data-integrity checks. The training pipeline does
    not call this function, so test files are never hashed during training.
    """
    try:
        with Path(hashes_path).open("r", encoding="utf-8") as file:
            recorded = json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read split hash manifest {hashes_path}: {exc}") from exc
    if (
        not isinstance(recorded, dict)
        or recorded.get("algorithm") != "sha256"
        or not isinstance(recorded.get("files"), dict)
        or any(not isinstance(path, str) or not isinstance(digest, str) for path, digest in recorded["files"].items())
    ):
        raise ValueError("Split hash manifest must contain SHA-256 hashes keyed by relative file path.")

    manifest_paths = set(_load_split_file_paths(split_manifest_path))
    recorded_paths = set(recorded["files"])
    missing = sorted(recorded_paths - manifest_paths)
    changed: list[str] = []
    root = Path(dataset_root).resolve()
    for relative_path in sorted(manifest_paths):
        path = (root / relative_path).resolve()
        if root not in path.parents:
            raise ValueError(f"Split path escapes the dataset directory: {relative_path}")
        if not path.is_file():
            missing.append(relative_path)
            continue
        if relative_path not in recorded["files"]:
            changed.append(relative_path)
            continue
        digest = hashlib.sha256()
        with path.open("rb") as image_file:
            for chunk in iter(lambda: image_file.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != recorded["files"][relative_path]:
            changed.append(relative_path)
    missing = sorted(set(missing))
    changed = sorted(set(changed))
    return {"ok": not missing and not changed, "missing": missing, "changed": changed}


def build_datasets(
    root: str | Path, seed: int = 42,
    image_size: int = MOBILENETV2_IMAGE_SIZE,
    split_manifest_path: str | Path | None = None,
) -> tuple[object, object, list[str]]:
    """Build train/validation datasets from the frozen manifest; never load test images."""
    manifest = load_or_create_split_manifest(root, split_manifest_path, seed=seed)
    # Validate only development images. In particular, do not decode, verify,
    # hash, or otherwise inspect test image contents during training.
    root_path = Path(root).resolve()
    for relative_path in manifest["splits"]["train"] + manifest["splits"]["validation"]:
        try:
            with Image.open(root_path / relative_path) as image:
                image.verify()
        except (OSError, ValueError) as exc:
            raise ValueError(f"Unreadable training/validation image: {relative_path}") from exc
    train_transform, validation_transform = make_transforms(image_size)
    # Separate ImageFolder instances give each subset its appropriate transform.
    from torchvision import datasets
    from torch.utils.data import Subset

    train_base = datasets.ImageFolder(str(root), transform=train_transform, loader=load_rgb)
    validation_base = datasets.ImageFolder(str(root), transform=validation_transform, loader=load_rgb)
    if train_base.classes != validation_base.classes or train_base.samples != validation_base.samples:
        raise RuntimeError("Dataset files changed while constructing the split")
    if {name: index for index, name in enumerate(train_base.classes)} != manifest["class_to_idx"]:
        raise ValueError("Split manifest class mapping differs from torchvision ImageFolder ordering.")
    sample_indices = {
        Path(path).resolve().relative_to(root_path).as_posix(): index
        for index, (path, _) in enumerate(train_base.samples)
    }
    train_indices = [sample_indices[path] for path in manifest["splits"]["train"]]
    validation_indices = [sample_indices[path] for path in manifest["splits"]["validation"]]
    return Subset(train_base, train_indices), Subset(validation_base, validation_indices), train_base.classes


def make_dataloaders(
    train_dataset, validation_dataset, batch_size: int = 32,
    num_workers: int = 0, seed: int = 42,
) -> tuple[DataLoader, DataLoader]:
    """Create PyTorch loaders; training shuffle order is reproducible by seed."""
    import torch
    from torch.utils.data import DataLoader

    generator = torch.Generator().manual_seed(seed)
    return (
        DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, generator=generator),
        DataLoader(validation_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers),
    )
