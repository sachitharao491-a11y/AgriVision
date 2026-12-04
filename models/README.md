# AgriVision models

The reusable MobileNetV2 architecture is defined in
`src/agrivision/model.py`. It defaults to torchvision's pretrained ImageNet
weights, replaces the classifier output with four logits, and freezes the
feature extractor so the new classifier can be trained first.

The dataset loader uses `torchvision.datasets.ImageFolder`, which sorts class
folder names alphabetically. With the current `data/tomato/` folders the
dynamically discovered indices are:

```text
0: Tomato___Bacterial_spot
1: Tomato___Early_blight
2: Tomato___Late_blight
3: Tomato___healthy
```

Training code should save the `class_to_idx` mapping returned by its dataset
loader beside model weights. Inference reconstructs the same architecture
through `create_model(pretrained=False, freeze_features=False)` before loading
the saved parameters.

## Verify the architecture

From the project root, with the virtual environment activated and PyTorch and
torchvision installed:

```powershell
$env:PYTHONPATH = "src"
python scripts/verify_model.py
```

The default command requests the actual torchvision ImageNet weights; if they
are not cached, torchvision may need to download them. To check only the model
shape without downloading weights:

```powershell
python scripts/verify_model.py --no-pretrained
```

The optional architecture test uses `--no-pretrained` internally because it
checks the model shape and trainable parameters, not learned predictions:

```powershell
python -m pytest tests/test_model.py -q
```

## Train the four-class model

The current dataset is arranged directly as four class folders under
`data/tomato/`. On first training, a seeded, stratified 70/15/15 split is saved
to `data/splits.json`. The training loader uses only the train and validation
file lists; it does not decode, verify, hash, or load test images. Once created,
the manifest is frozen: adding or removing dataset files causes training to
stop until the split manifest is deliberately reviewed and updated.

From the project root in an environment with compatible PyTorch and torchvision
installed:

```powershell
$env:PYTHONPATH = "src"
python src/train.py --epochs 5 --batch-size 16 --learning-rate 0.001
```

The best checkpoint is saved to `models/best_model.pth`, and per-epoch metrics
are saved to `models/training_history.json`. Pass `--output-dir` to write both
files elsewhere. Reduce memory use with
`--batch-size 8`. To continue an AgriVision training checkpoint, pass
`--resume`; this requires a checkpoint containing optimizer state and matching
class mapping and model configuration. A checkpoint is only replaced when
validation accuracy improves, or ties with lower validation loss.

## Evaluate a held-out test set

Evaluation requires a separate directory containing one immediate class folder
per category. The evaluator checks that every class is represented and compares
SHA-256 file hashes against the development-data manifest stored in the
checkpoint. It refuses to evaluate a set with overlapping images or a
checkpoint without the manifest. The current checkout has no held-out test set
or trained checkpoint, so no Day 7 scores can be produced yet.

After training and supplying an independent test directory, run:

```powershell
$env:PYTHONPATH = "src"
python src/evaluate.py --checkpoint models/best_model.pth --test-root path/to/held_out_test
```

Evaluation writes a classification report, metrics JSON, and confusion matrix
PNG under `results/`. Do not use these results for model selection or claim
real-world disease diagnosis performance from this benchmark alone.
