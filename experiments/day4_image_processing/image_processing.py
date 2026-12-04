"""Explore MobileNetV2 image preprocessing using a real dataset image.

Run from the project root with:
    python experiments/day4_image_processing/image_processing.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = PROJECT_ROOT / "data" / "tomato"
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
IMAGE_SIZE = 224


def find_dataset_image(dataset_root: Path = DATASET_ROOT) -> Path:
    """Return the first readable-looking image in sorted class-folder order."""
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset folder was not found: {dataset_root}")
    images = sorted(
        path for path in dataset_root.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not images:
        raise FileNotFoundError(f"No supported images were found under {dataset_root}")
    return images[0]


def load_rgb_image(image_path: str | Path) -> Image.Image:
    """Open an image safely and convert grayscale or other modes to RGB."""
    try:
        with Image.open(image_path) as image:
            image.load()
            return image.convert("RGB")
    except (OSError, ValueError) as exc:
        raise ValueError(f"Could not read image '{image_path}': {exc}") from exc


def make_preprocessing_transform():
    """Build a 224-square transform using torchvision's MobileNetV2 weights stats."""
    try:
        import torch  # noqa: F401 - required by torchvision transforms
        from torchvision import transforms
        from torchvision.models import MobileNet_V2_Weights
    except ImportError as exc:
        raise RuntimeError(
            "Image tensor processing needs PyTorch and torchvision. Install them using "
            "the selector at https://pytorch.org/get-started/locally/."
        ) from exc

    # Normalization statistics live on the weights' preset transform in
    # current torchvision versions; they are not guaranteed metadata keys.
    weights_transform = MobileNet_V2_Weights.DEFAULT.transforms()
    mean = weights_transform.mean
    std = weights_transform.std
    return transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    ), mean, std


def process_image(image: Image.Image):
    """Return the normalized tensor, its one-image batch, and normalization stats."""
    rgb_image = image.convert("RGB")
    transform, mean, std = make_preprocessing_transform()
    tensor = transform(rgb_image)
    import torch

    batch_tensor = tensor.unsqueeze(0)

    # These checks are deliberately simple and make the expected shapes explicit.
    assert rgb_image.mode == "RGB"
    assert tuple(tensor.shape) == (3, IMAGE_SIZE, IMAGE_SIZE)
    assert tuple(batch_tensor.shape) == (1, 3, IMAGE_SIZE, IMAGE_SIZE)
    assert torch.isfinite(tensor).all().item()
    return tensor, batch_tensor, mean, std


def show_images(original: Image.Image, normalized_tensor, mean, std) -> None:
    """Show the source and a displayable RGB view with normalization reversed."""
    try:
        import matplotlib.pyplot as plt
        import torch
    except ImportError:
        print("Matplotlib is not installed; skipping the image windows.")
        return

    # Reverse Normalize: pixel = normalized_pixel * standard_deviation + mean.
    mean_tensor = torch.tensor(mean).view(3, 1, 1)
    std_tensor = torch.tensor(std).view(3, 1, 1)
    display_tensor = (normalized_tensor.cpu() * std_tensor + mean_tensor).clamp(0, 1)
    display_image = display_tensor.permute(1, 2, 0).numpy()

    figure, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].imshow(original)
    axes[0].set_title("Original RGB image")
    axes[1].imshow(display_image)
    axes[1].set_title("Resized view (normalization reversed)")
    for axis in axes:
        axis.axis("off")
    figure.tight_layout()
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "image", nargs="?", type=Path,
        help="Optional image path; by default use an image in data/tomato.",
    )
    parser.add_argument(
        "--no-display", action="store_true",
        help="Print checks without opening image windows (useful in automated runs).",
    )
    args = parser.parse_args()

    image_path = args.image or find_dataset_image()
    original = load_rgb_image(image_path)
    print(f"Image: {image_path}")
    print(f"Original dimensions (width x height): {original.width} x {original.height}")
    print(f"Image mode after RGB conversion: {original.mode}")

    try:
        tensor, batch_tensor, mean, std = process_image(original)
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc

    print(f"Processed tensor dimensions (C x H x W): {tuple(tensor.shape)}")
    print(f"Batch tensor dimensions (N x C x H x W): {tuple(batch_tensor.shape)}")
    print(f"Tensor data type: {tensor.dtype}")
    print(f"Normalized tensor range: {tensor.min().item():.4f} to {tensor.max().item():.4f}")
    import torch
    print(f"Finite values: {bool(torch.isfinite(tensor).all().item())}")
    print(f"MobileNetV2 normalization mean: {tuple(mean)}")
    print(f"MobileNetV2 normalization std: {tuple(std)}")

    if not args.no_display:
        show_images(original, tensor, mean, std)


if __name__ == "__main__":
    main()
