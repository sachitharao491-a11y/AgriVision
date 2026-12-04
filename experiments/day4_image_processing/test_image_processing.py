"""Checks for the Day 4 preprocessing experiment, using the real local dataset."""

import importlib.util
import subprocess
import sys
import unittest
from pathlib import Path

from experiments.day4_image_processing import image_processing


PROJECT_ROOT = Path(__file__).resolve().parents[2]
HAS_TORCH = bool(importlib.util.find_spec("torch") and importlib.util.find_spec("torchvision"))


class ImageLoadingTests(unittest.TestCase):
    def test_dataset_image_loads_and_is_rgb(self):
        image_path = image_processing.find_dataset_image()
        image = image_processing.load_rgb_image(image_path)
        self.assertTrue(image_path.is_file())
        self.assertEqual(image.mode, "RGB")
        self.assertGreater(image.width, 0)
        self.assertGreater(image.height, 0)


@unittest.skipUnless(HAS_TORCH, "PyTorch and torchvision are required for tensor checks")
class TensorProcessingTests(unittest.TestCase):
    def test_tensor_shapes_and_finite_values(self):
        import torch

        image = image_processing.load_rgb_image(image_processing.find_dataset_image())
        tensor, batch_tensor, _, _ = image_processing.process_image(image)
        self.assertEqual(tuple(tensor.shape), (3, 224, 224))
        self.assertEqual(tuple(batch_tensor.shape), (1, 3, 224, 224))
        self.assertTrue(torch.isfinite(tensor).all().item())

    def test_script_executes_without_opening_windows(self):
        script_path = PROJECT_ROOT / "experiments" / "day4_image_processing" / "image_processing.py"
        result = subprocess.run(
            [sys.executable, str(script_path), "--no-display"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Processed tensor dimensions (C x H x W): (3, 224, 224)", result.stdout)
        self.assertIn("Batch tensor dimensions (N x C x H x W): (1, 3, 224, 224)", result.stdout)


if __name__ == "__main__":
    unittest.main()
