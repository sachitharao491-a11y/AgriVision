"""Streamlit-independent image prediction API and small command-line runner."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from agrivision.inference import (
    CHECKPOINT_PATH,
    CheckpointError,
    ImagePredictor,
    display_class_name,
    load_predictor,
    predict as predict_image,
)

__all__ = [
    "CHECKPOINT_PATH",
    "CheckpointError",
    "ImagePredictor",
    "display_class_name",
    "load_predictor",
    "predict_image",
]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Path to one JPG, JPEG, or PNG image.")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_PATH)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    try:
        predictor = load_predictor(args.checkpoint)
        with Image.open(args.image) as source:
            source.load()
            image = source.convert("RGB")
        result = predict_image(image, predictor)
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from exc
    except CheckpointError as exc:
        raise SystemExit(f"Checkpoint could not be loaded: {exc}") from exc
    except (OSError, ValueError, UnidentifiedImageError) as exc:
        raise SystemExit("Image could not be opened or processed. Choose a valid JPG, JPEG, or PNG image.") from exc
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
