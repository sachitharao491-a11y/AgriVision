"""Initialize the AgriVision MobileNetV2 and check its output dimensions."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import torch

from agrivision.model import DEFAULT_IMAGE_SIZE, NUM_CLASSES, create_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument(
        "--no-pretrained", action="store_true",
        help="Skip downloading/loading ImageNet weights (architecture check only).",
    )
    args = parser.parse_args()
    if args.image_size < 1:
        parser.error("--image-size must be positive")

    model = create_model(pretrained=not args.no_pretrained, freeze_features=True)
    model.eval()

    class_folders = sorted(
        path.name for path in (PROJECT_ROOT / "data" / "tomato").iterdir()
        if path.is_dir()
    )
    if len(class_folders) == NUM_CLASSES:
        print("Dataset ImageFolder class-to-index order:")
        for index, class_name in enumerate(class_folders):
            print(f"  {index}: {class_name}")
    else:
        print(f"Dataset class folders found: {len(class_folders)} (model output size: {NUM_CLASSES})")

    trainable_count = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    frozen_feature_parameters = all(not parameter.requires_grad for parameter in model.features.parameters())
    assert model.classifier[1].out_features == NUM_CLASSES
    assert frozen_feature_parameters
    assert trainable_count > 0
    assert all(torch.isfinite(parameter).all().item() for parameter in model.parameters())
    print(f"ImageNet pretrained weights: {'disabled' if args.no_pretrained else 'enabled'}")
    print(f"Trainable parameters (classifier): {trainable_count:,}")
    print("All model parameters contain finite values.")

    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    for device in devices:
        model = model.to(device)
        dummy_batch = torch.zeros(1, 3, args.image_size, args.image_size, device=device)
        with torch.inference_mode():
            output = model(dummy_batch)
        assert tuple(output.shape) == (1, NUM_CLASSES)
        assert torch.isfinite(output).all().item()
        print(f"{device}: output shape {list(output.shape)}; finite values verified")


if __name__ == "__main__":
    main()
