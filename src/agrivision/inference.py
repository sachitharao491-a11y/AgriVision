"""Safe inference for the trained AgriVision MobileNetV2 checkpoint.

The checkpoint is an application artifact at ``models/best_model.pth``. It must
contain ``model_state_dict`` and ``class_to_idx`` entries. No model is created
with random weights when the artifact is missing or invalid.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO
import warnings

from PIL import Image, ImageOps, UnidentifiedImageError

from .dataset import make_transforms
from .model import create_model

CHECKPOINT_PATH = Path(__file__).resolve().parents[2] / "models" / "best_model.pth"
SUPPORTED_FORMATS = frozenset({"JPG", "JPEG", "PNG"})
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
EXPECTED_CLASSES = frozenset(
    {"Tomato___healthy", "Tomato___Early_blight", "Tomato___Late_blight", "Tomato___Bacterial_spot"}
)
EXPECTED_MODEL_CONFIG = {
    "architecture": "mobilenet_v2",
    "num_classes": 4,
    "image_size": 224,
    "pretrained_weights": "MobileNet_V2_Weights.DEFAULT",
    "frozen_feature_extractor": True,
}


class CheckpointError(ValueError):
    """Raised when a checkpoint is missing, unsafe, or incompatible."""


@dataclass
class ImagePredictor:
    """Loaded model and saved class ordering, ready to reuse for many images."""

    model: object
    classes: list[str]
    transform: object
    device: object


def load_rgb_image(
    source: bytes | bytearray | BinaryIO,
    *,
    max_bytes: int = MAX_UPLOAD_BYTES,
    max_pixels: int = MAX_IMAGE_PIXELS,
) -> Image.Image:
    """Decode an uploaded image, apply EXIF orientation, and return RGB pixels."""
    if max_pixels < 1:
        raise ValueError("Maximum image pixel count must be positive.")
    if source is None:
        raise ValueError("No image was provided.")
    if isinstance(source, (bytes, bytearray)):
        payload = bytes(source)
    else:
        payload = source.read(max_bytes + 1)
    if not payload:
        raise ValueError("The uploaded file is empty.")
    if len(payload) > max_bytes:
        raise ValueError(f"Image is too large. Maximum upload size is {max_bytes // (1024 * 1024)} MB.")
    try:
        # Convert Pillow's default decompression-bomb warning into a rejection,
        # and enforce this app's lower, explicit pixel budget before decoding.
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(__import__("io").BytesIO(payload)) as image:
                if (image.format or "").upper() not in SUPPORTED_FORMATS:
                    raise ValueError("Unsupported image format. Upload a JPG, JPEG, or PNG image.")
                if image.width * image.height > max_pixels:
                    raise ValueError(
                        f"Image dimensions exceed the safe limit of {max_pixels:,} pixels."
                    )
                image = ImageOps.exif_transpose(image)
                image.load()
                return image.convert("RGB")
    except ValueError:
        raise
    except (Image.DecompressionBombWarning, Image.DecompressionBombError) as exc:
        raise ValueError("Image dimensions exceed Pillow's safe decoding limit.") from exc
    except (OSError, UnidentifiedImageError, SyntaxError) as exc:
        raise ValueError("This file is not a valid, readable JPG, JPEG, or PNG image.") from exc


def _safe_torch_load(path: Path, torch):
    """Load tensor weights only; fail closed on older PyTorch without safe loading."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError as exc:
        raise RuntimeError(
            "This PyTorch version does not support safe weights_only checkpoint loading. "
            "Upgrade PyTorch to a current release and try again."
        ) from exc


def load_model(checkpoint_path: str | Path = CHECKPOINT_PATH):
    """Load the trained MobileNetV2, saved class mapping, and evaluation transform."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError("Trained model checkpoint not found. Add the actual checkpoint at models/best_model.pth.")
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Prediction requires PyTorch and torchvision.") from exc

    try:
        checkpoint = _safe_torch_load(path, torch)
    except Exception as exc:
        raise CheckpointError(f"Could not safely load the trained checkpoint: {exc}") from exc
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint or "class_to_idx" not in checkpoint:
        raise CheckpointError("Invalid checkpoint format: expected model_state_dict and class_to_idx entries.")

    model_config = checkpoint.get("model_config")
    if model_config != EXPECTED_MODEL_CONFIG:
        raise CheckpointError("Checkpoint model configuration is missing or incompatible with AgriVision MobileNetV2.")

    class_to_idx = checkpoint["class_to_idx"]
    if not isinstance(class_to_idx, dict) or set(class_to_idx) != EXPECTED_CLASSES:
        raise CheckpointError("Invalid checkpoint class mapping: expected the four AgriVision tomato classes.")
    if any(type(i) is not int for i in class_to_idx.values()) or set(class_to_idx.values()) != set(range(4)):
        raise CheckpointError("Invalid checkpoint class mapping: indices must be unique integers from 0 to 3.")
    classes = [name for name, _ in sorted(class_to_idx.items(), key=lambda item: item[1])]

    try:
        model = create_model(pretrained=False, freeze_features=False)
    except ImportError as exc:
        raise RuntimeError("Prediction requires a compatible torchvision installation.") from exc
    try:
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    except (RuntimeError, TypeError) as exc:
        raise CheckpointError("Checkpoint weights do not match the expected MobileNetV2 architecture.") from exc

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    try:
        _, evaluation_transform = make_transforms(model_config["image_size"])
    except ImportError as exc:
        raise RuntimeError("Prediction requires a compatible torchvision installation.") from exc
    return model, classes, evaluation_transform, device


def load_predictor(checkpoint_path: str | Path = CHECKPOINT_PATH) -> ImagePredictor:
    """Load one predictor to reuse across multiple image requests."""
    model, classes, transform, device = load_model(checkpoint_path)
    return ImagePredictor(model, classes, transform, device)


def display_class_name(class_name: str) -> str:
    """Convert a saved dataset folder name to a short, readable category label."""
    suffix = class_name.split("___", maxsplit=1)[-1].lower()
    labels = {
        "healthy": "Healthy",
        "early_blight": "Early blight",
        "late_blight": "Late blight",
        "bacterial_spot": "Bacterial spot",
    }
    return labels.get(suffix, suffix.replace("_", " ").title())


def predict_image(image: Image.Image, model, classes: list[str], transform, device) -> dict:
    """Return the predicted class and normalized model scores for an image."""
    if not isinstance(image, Image.Image):
        raise ValueError("Provide a valid PIL image.")
    if len(classes) != 4:
        raise ValueError("Loaded model must have exactly four saved classes.")
    import torch

    try:
        rgb = image.convert("RGB")
        batch = transform(rgb).unsqueeze(0).to(device)
    except (OSError, TypeError, ValueError) as exc:
        raise ValueError("Image could not be converted or preprocessed for prediction.") from exc
    model.eval()
    with torch.inference_mode():
        logits = model(batch)
        if logits.ndim != 2 or logits.shape[0] != 1 or logits.shape[1] != len(classes):
            raise ValueError("Model output shape does not match the saved class mapping.")
        if not torch.isfinite(logits).all().item():
            raise ValueError("Model returned non-finite output values.")
        scores = torch.softmax(logits, dim=1)[0].detach().cpu()
    score_values = [float(value) for value in scores.tolist()]
    if not all(torch.isfinite(value).item() for value in scores):
        raise ValueError("Model returned non-finite class scores.")
    predicted_index = int(scores.argmax().item())
    return {
        "predicted_class": classes[predicted_index],
        "scores": dict(zip(classes, score_values)),
        "highest_scoring_class": classes[predicted_index],
    }


def predict(image: Image.Image, predictor: ImagePredictor) -> dict:
    """Predict a PIL image and return human-readable labels and model scores.

    Softmax scores are normalized model outputs, not calibrated diagnostic
    probabilities or certainty that a disease is present.
    """
    if not isinstance(predictor, ImagePredictor):
        raise ValueError("Provide a predictor returned by load_predictor().")
    raw_result = predict_image(image, predictor.model, predictor.classes, predictor.transform, predictor.device)
    display_scores = {
        display_class_name(class_name): score
        for class_name, score in raw_result["scores"].items()
    }
    predicted = display_class_name(raw_result["predicted_class"])
    return {
        "predicted_class": predicted,
        "scores": display_scores,
        "highest_scoring_class": predicted,
        "score_interpretation": "Normalized model outputs, not calibrated diagnostic probabilities.",
    }
