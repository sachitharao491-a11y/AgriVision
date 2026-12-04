# AgriVision AI

AgriVision AI is a Streamlit application for viewing MobileNetV2 model outputs
for tomato leaf photographs. It supports Healthy, Early Blight, Late Blight,
and Bacterial Spot.

## Environment setup

Use Python 3.11 or newer so the current PyTorch release line has a supported
interpreter. From the project root, create and activate a virtual environment
in PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install a PyTorch and torchvision build suited to your operating system and
GPU from [the PyTorch install selector](https://pytorch.org/get-started/locally/),
then install the remaining requirements:

```powershell
python -m pip install -r requirements.txt
```

## Model checkpoint

Put the actual trained checkpoint at `models/best_model.pth`. It must be a
PyTorch weights-only-loadable dictionary with `model_state_dict`,
`class_to_idx`, and the expected MobileNetV2 `model_config`. The class mapping
must contain the four dataset class names and their actual training indices.
The loader reconstructs MobileNetV2 with a four-output classifier and rejects
mismatched mappings or weights. It does not create substitute weights or infer
class order from a guessed order.

The current project checkout does not contain this checkpoint. The app will
show a clear error until the trained artifact is supplied. A checkpoint saved
as a bare `state_dict` without its class mapping is insufficient for correct
inference.

## Launch

From the project root in the activated environment:

```powershell
streamlit run app.py
```

Streamlit loads the model once and caches it across reruns. It uses CUDA if
PyTorch reports a working CUDA device; otherwise it uses CPU. Uploads may be
JPG, JPEG, or PNG, up to 10 MB and 25 million decoded pixels. RGB, grayscale,
and RGBA images are converted to RGB. Pillow decompression-bomb warnings and
errors are rejected. Inference uses the same resize, center crop, tensor conversion, and
ImageNet normalization transform as validation during training. The displayed
confidence is the model's top normalized softmax score, not a calibrated
probability or guarantee of diagnostic correctness.

## Tests

```powershell
$env:PYTHONPATH = "src"
python -m pytest
```

Image validation tests run without PyTorch. Tests requiring the trained
checkpoint are skipped when it is absent; they must be run again after placing
the real checkpoint in `models/best_model.pth`. This checkout does not include
that checkpoint, so genuine model predictions cannot be made until it is
provided. The PlantVillage data is split into frozen, stratified 70/15/15
train, validation, and test file lists in `data/splits.json`. Checkpoint
selection uses validation only. No test-set scores or real-world field
performance are claimed.

## Limitations

The scores are normalized model outputs, not calibrated or guaranteed
probabilities of disease. Predictions can be wrong, particularly for poor
lighting, non-tomato leaves, or images unlike the training data. Use the app as
educational support; it does not replace an assessment by a qualified
agricultural expert and it does not provide treatment advice.
