"""Inference contract tests; integration checks run only with the real checkpoint."""

import importlib.util
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from agrivision.inference import (
    CHECKPOINT_PATH,
    EXPECTED_CLASSES,
    CheckpointError,
    load_model,
    load_rgb_image,
    predict_image,
)


class UploadTests(unittest.TestCase):
    def test_grayscale_and_palette_images_become_rgb(self):
        for mode in ("L", "P"):
            with self.subTest(mode=mode):
                image = Image.new(mode, (12, 9), 90)
                buffer = io.BytesIO()
                image.save(buffer, format="PNG")
                converted = load_rgb_image(buffer.getvalue())
                self.assertEqual(converted.mode, "RGB")
                self.assertEqual(converted.size, (12, 9))

    def test_jpg_jpeg_png_rgb_grayscale_and_rgba_are_converted_to_rgb(self):
        cases = (("RGB", "JPEG"), ("L", "JPEG"), ("RGBA", "PNG"), ("RGB", "PNG"))
        for mode, image_format in cases:
            with self.subTest(mode=mode, image_format=image_format):
                image = Image.new(mode, (12, 9), 90)
                buffer = io.BytesIO()
                image.save(buffer, format=image_format)
                converted = load_rgb_image(buffer.getvalue())
                self.assertEqual(converted.mode, "RGB")
                self.assertEqual(converted.size, (12, 9))

    def test_empty_corrupt_unsupported_and_large_files_are_rejected(self):
        for payload in (b"", b"not an image"):
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    load_rgb_image(payload)
        bmp = io.BytesIO()
        Image.new("RGB", (2, 2)).save(bmp, format="BMP")
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            load_rgb_image(bmp.getvalue())
        with self.assertRaisesRegex(ValueError, "too large"):
            load_rgb_image(b"12345", max_bytes=4)

    def test_images_over_configured_pixel_limit_are_rejected_before_decode(self):
        payload = io.BytesIO()
        Image.new("RGB", (40, 30)).save(payload, format="PNG")
        with self.assertRaisesRegex(ValueError, "safe limit of 1,000 pixels"):
            load_rgb_image(payload.getvalue(), max_pixels=1_000)

    def test_pillow_decompression_bomb_warning_and_error_are_rejected(self):
        for dimension in (40, 50):
            with self.subTest(dimension=dimension):
                payload = io.BytesIO()
                Image.new("RGB", (dimension, dimension)).save(payload, format="PNG")
                # Pillow normally warns above MAX_IMAGE_PIXELS and errors above
                # twice that value. Keep the app's own cap higher for this test.
                with patch.object(Image, "MAX_IMAGE_PIXELS", 1_000):
                    with self.assertRaisesRegex(ValueError, "Pillow's safe decoding limit"):
                        load_rgb_image(payload.getvalue(), max_pixels=10_000)

    def test_pixel_limit_must_be_positive(self):
        with self.assertRaisesRegex(ValueError, "must be positive"):
            load_rgb_image(b"image", max_pixels=0)

    def test_missing_checkpoint_has_actionable_error(self):
        with self.assertRaisesRegex(FileNotFoundError, "(?i)trained model checkpoint not found"):
            load_model(CHECKPOINT_PATH.parent / "missing-checkpoint.pth")

    def test_invalid_checkpoint_format_is_rejected(self):
        class FakeTorch:
            @staticmethod
            def load(*args, **kwargs):
                return {"model_state_dict": {}, "class_to_idx": {}}

        with tempfile.NamedTemporaryFile() as checkpoint:
            with patch.dict(sys.modules, {"torch": FakeTorch}):
                with self.assertRaisesRegex(CheckpointError, "model configuration is missing or incompatible"):
                    load_model(checkpoint.name)

    def test_corrupt_checkpoint_is_reported_without_fallback(self):
        class FakeTorch:
            @staticmethod
            def load(*args, **kwargs):
                raise RuntimeError("corrupt archive")

        with tempfile.NamedTemporaryFile() as checkpoint:
            with patch.dict(sys.modules, {"torch": FakeTorch}):
                with self.assertRaisesRegex(CheckpointError, "Could not safely load"):
                    load_model(checkpoint.name)


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("torchvision"),
    "PyTorch/torchvision are not installed",
)
class CheckpointIntegrationTests(unittest.TestCase):
    @unittest.skipUnless(CHECKPOINT_PATH.is_file(), "real trained checkpoint is not present")
    def test_actual_checkpoint_mapping_output_and_cpu_inference(self):
        import torch
        from agrivision.dataset import make_transforms

        cpu_model, classes, cpu_transform, _ = load_model()
        self.assertEqual(len(classes), 4)
        self.assertEqual(set(classes), EXPECTED_CLASSES)
        dataset_root = Path(__file__).resolve().parents[1] / "data" / "tomato"
        dataset_classes = sorted(path.name for path in dataset_root.iterdir() if path.is_dir())
        self.assertEqual(classes, dataset_classes)
        # This checks the real trained model artifact on CPU when available.
        cpu_model.to(torch.device("cpu"))
        cpu_model.eval()
        sample_path = dataset_root / dataset_classes[0]
        sample_path = next(path for path in sorted(sample_path.iterdir()) if path.is_file())
        sample = load_rgb_image(sample_path.read_bytes())
        _, validation_transform = make_transforms()
        self.assertTrue(torch.equal(cpu_transform(sample), validation_transform(sample)))
        tensor = cpu_transform(sample).unsqueeze(0)
        with torch.inference_mode():
            raw = cpu_model(tensor)
        self.assertEqual(tuple(raw.shape), (1, 4))
        result = predict_image(sample, cpu_model, classes, cpu_transform, torch.device("cpu"))
        repeated_result = predict_image(sample, cpu_model, classes, cpu_transform, torch.device("cpu"))
        self.assertEqual(set(result), {"predicted_class", "scores", "highest_scoring_class"})
        self.assertEqual(len(result["scores"]), 4)
        self.assertTrue(all(torch.isfinite(torch.tensor(list(result["scores"].values())))))
        self.assertAlmostEqual(sum(result["scores"].values()), 1.0, places=5)
        self.assertIn(result["predicted_class"], EXPECTED_CLASSES)
        self.assertEqual(result["predicted_class"], result["highest_scoring_class"])
        self.assertEqual(result, repeated_result)

if __name__ == "__main__":
    unittest.main()
