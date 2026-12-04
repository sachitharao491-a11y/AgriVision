"""Reusable MobileNetV2 model factory for AgriVision."""

from __future__ import annotations

NUM_CLASSES = 4
DEFAULT_IMAGE_SIZE = 224


def create_model(*, pretrained: bool = True, freeze_features: bool = True):
    """Create MobileNetV2 with a four-class head.

    By default the official ImageNet weights are loaded and the feature
    extractor is frozen, leaving the classifier head trainable. Set
    ``pretrained=False`` only when reconstructing the architecture before
    loading a complete trained checkpoint or when explicitly testing its shape.
    """
    import torch
    from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

    weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = mobilenet_v2(weights=weights)
    input_features = model.classifier[1].in_features
    model.classifier[1] = torch.nn.Linear(input_features, NUM_CLASSES)

    if freeze_features:
        for parameter in model.features.parameters():
            parameter.requires_grad = False

    return model
