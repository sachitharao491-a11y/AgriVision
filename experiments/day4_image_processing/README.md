# Day 4: Image Processing

This small experiment uses an existing image from `data/tomato/`. It does not
download data, train a model, or change the main training pipeline.

## Dataset found in this project

The dataset has four class folders:

- `Tomato___Bacterial_spot`
- `Tomato___Early_blight`
- `Tomato___healthy`
- `Tomato___Late_blight`

There are 6,627 image files: 6,626 `.JPG` files and one `.jpeg` file. A Pillow
scan opened all 6,627 images successfully and found them all in RGB mode. One
sample image from each class is 256 x 256 pixels. `SOURCE.txt` is dataset
metadata, not an image.

## Run the experiment

Install the project's dependencies first. PyTorch and torchvision should be
installed using the build appropriate for your computer from
[pytorch.org](https://pytorch.org/get-started/locally/); then install the
remaining packages with `python -m pip install -r requirements.txt`.

From the project root:

```powershell
python experiments/day4_image_processing/image_processing.py
```

The script picks the first supported image in sorted folder order. You may
provide a different image path instead:

```powershell
python experiments/day4_image_processing/image_processing.py "data/tomato/Tomato___healthy/example.JPG"
```

For a run without image windows (for example, in an automated check):

```powershell
python experiments/day4_image_processing/image_processing.py --no-display
```

The optional image argument and `--no-display` can be used together. The script
prints original dimensions, RGB mode, processed tensor dimensions and type,
normalized value range, finite-value status, and the batch shape. When
Matplotlib is installed, it displays the original and processed image side by
side.

## What the preprocessing does

1. Opens one real dataset photograph and converts it to RGB. This ensures the
   image has three color channels, even if a future input is grayscale or uses
   a palette.
2. Resizes it to 224 x 224 pixels.
3. Converts it to a floating-point PyTorch tensor with shape `3 x 224 x 224`.
   Tensor channel values before normalization are scaled to 0 through 1.
4. Normalizes each channel with the mean and standard deviation recorded in
   `torchvision.models.MobileNet_V2_Weights.DEFAULT`, the standard pretrained
   MobileNetV2 weights. The resulting values are generally no longer between
   0 and 1; the exact printed range depends on the image.
5. Adds a batch dimension, giving shape `1 x 3 x 224 x 224`. Models expect a
   batch dimension even when processing one image.

Normalization shifts and scales each color channel. A normalized tensor is
therefore not an ordinary RGB image, and displaying its values directly can
produce clipped or misleading colors. The script reverses normalization for
the preview by multiplying by the standard deviation and adding the mean, then
clipping values to the display range.

## Verification

The experiment's tests check that a real dataset image loads as RGB, that
preprocessing creates the expected image and batch shapes, and that tensor
values are finite. The tensor checks require PyTorch and torchvision; they are
skipped when those packages are not installed.

From the project root:

```powershell
$env:PYTHONPATH = "src"
python -m pytest experiments/day4_image_processing
```
