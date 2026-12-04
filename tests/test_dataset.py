"""Small synthetic tests for dataset inspection and reproducible splitting."""

import tempfile
import unittest
import importlib.util
from pathlib import Path

from PIL import Image

from agrivision.dataset import inspect_dataset, split_indices


class DatasetTests(unittest.TestCase):
    def test_inspection_counts_good_files_and_reports_others(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            healthy = root / "Tomato___healthy"
            diseased = root / "Tomato___Early_blight"
            healthy.mkdir()
            diseased.mkdir()
            Image.new("L", (12, 12), 100).save(healthy / "gray.png")
            (healthy / "notes.txt").write_text("not an image")
            (diseased / "broken.jpg").write_bytes(b"broken image")

            result = inspect_dataset(root)
            self.assertEqual(result.class_counts, {"Tomato___Early_blight": 0, "Tomato___healthy": 1})
            self.assertEqual(len(result.unsupported_files), 1)
            self.assertEqual(len(result.unreadable_files), 1)

    def test_split_is_reproducible_stratified_and_disjoint(self):
        targets = [0] * 10 + [1] * 5 + [2]
        first = split_indices(targets, validation_fraction=0.2, seed=7)
        self.assertEqual(first, split_indices(targets, validation_fraction=0.2, seed=7))
        train, validation = first
        self.assertFalse(set(train) & set(validation))
        self.assertEqual(set(train) | set(validation), set(range(len(targets))))
        self.assertEqual({targets[i] for i in validation}, {0, 1})
        self.assertIn(15, train)  # singleton class remains in training

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("torchvision"), "PyTorch/torchvision are not installed")
    def test_build_datasets_converts_grayscale_to_rgb_tensor(self):
        from agrivision.dataset import build_datasets

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("alpha", "beta"):
                class_dir = root / name
                class_dir.mkdir()
                for index in range(3):
                    Image.new("L", (30, 30), 100).save(class_dir / f"{index}.png")
            train, validation, classes = build_datasets(root, seed=3)
            image, label = train[0]
            self.assertEqual(classes, ["alpha", "beta"])
            self.assertEqual(tuple(image.shape), (3, 224, 224))
            self.assertIn(label, (0, 1))
            self.assertEqual(len(validation), 2)

    def test_inspection_finds_corrupt_images_before_loader_use(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            class_dir = root / "healthy"
            class_dir.mkdir()
            (class_dir / "broken.png").write_bytes(b"not really a png")
            result = inspect_dataset(root)
            self.assertEqual(result.unreadable_files, (class_dir / "broken.png",))


if __name__ == "__main__":
    unittest.main()
