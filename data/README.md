# Dataset folder

Place a dataset under `data/tomato/` with one immediate subfolder per class.
The folder names become the class names and are discovered automatically:

```text
data/tomato/
├── Tomato___healthy/
├── Tomato___Early_blight/
├── Tomato___Late_blight/
└── Tomato___Bacterial_spot/
```

Images may be JPG/JPEG, PNG, BMP, TIFF, or WebP. The inspector reports other
files and supported image files that cannot be read. It does not change source
images. No dataset is included or downloaded. For every dataset, record its
source, license, and download size before obtaining it.

Run commands from the repository root after installing requirements:

```powershell
$env:PYTHONPATH = "src"
python -c "from agrivision.dataset import inspect_dataset, print_class_distribution; report = inspect_dataset('data/tomato'); print_class_distribution(report); print('Unsupported:', *report.unsupported_files, sep='\n  '); print('Unreadable:', *report.unreadable_files, sep='\n  ')"
```

The training pipeline creates a seeded, stratified 70/15/15 train/validation/test
assignment on first use and freezes its file lists in `data/splits.json`. It
trains and selects checkpoints using only train and validation files; test
image contents are not read during training. The manifest stops training if
dataset files are added or removed. Exact copied files can be checked by hash
during evaluation, but visually similar images and images from the same plant,
field, or capture session are not grouped automatically. Such related images
can still leak across splits and make scores optimistic.
