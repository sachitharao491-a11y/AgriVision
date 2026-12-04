"""Prediction module tests; model inference requires the real checkpoint."""

import importlib.util
import io
import unittest
from pathlib import Path

from PIL import Image

from predict import (
    CHECKPOINT_PATH,
    ImagePredictor,
    display_class_name,
    load_predictor,
    predict_image,
)
from agrivision.inference import predict
from agrivision.inference import load_rgb_image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
HAS_TORCH = bool(importlib.util.find_spec("torch") and importlib.util.find_spec("torchvision"))


class PredictionPreflightTests(unittest.TestCase):
    def test_real_sample_from_each_dataset_class_loads_as_rgb(self):
        class_dirs = sorted(path for path in (PROJECT_ROOT / "data" / "tomato").iterdir() if path.is_dir())
        self.assertEqual(len(class_dirs), 4)
        for class_dir in class_dirs:
            with self.subTest(class_name=class_dir.name):
                sample = next(path for path in sorted(class_dir.iterdir()) if path.is_file())
                image = load_rgb_image(sample.read_bytes())
                self.assertEqual(image.mode, "RGB")
                self.assertGreater(image.width, 0)
                self.assertGreater(image.height, 0)

    def test_invalid_image_and_missing_checkpoint_are_reported(self):
        with self.assertRaisesRegex(ValueError, "valid, readable"):
            load_rgb_image(b"not an image")
        with self.assertRaisesRegex(FileNotFoundError, "checkpoint not found"):
            load_predictor(CHECKPOINT_PATH.parent / "missing-checkpoint.pth")

    def test_invalid_pil_input_is_rejected_without_loading_torch(self):
        with self.assertRaisesRegex(ValueError, "valid PIL image"):
            predict_image(None, ImagePredictor(None, [], None, None))

    def test_display_names_do_not_reorder_model_classes(self):
        raw_names = [
            "Tomato___Bacterial_spot",
            "Tomato___Early_blight",
            "Tomato___Late_blight",
            "Tomato___healthy",
        ]
        self.assertEqual(
            [display_class_name(name) for name in raw_names],
            ["Bacterial spot", "Early blight", "Late blight", "Healthy"],
        )


@unittest.skipUnless(HAS_TORCH and CHECKPOINT_PATH.is_file(), "PyTorch/torchvision or the actual trained checkpoint is missing")
class RealCheckpointPredictionTests(unittest.TestCase):
    def test_real_images_from_each_class_produce_normalized_cpu_scores(self):
        import torch

        predictor = load_predictor(CHECKPOINT_PATH)
        predictor.model.to("cpu")
        predictor.device = torch.device("cpu")
        class_dirs = sorted(path for path in (PROJECT_ROOT / "data" / "tomato").iterdir() if path.is_dir())
        for class_dir in class_dirs:
            with self.subTest(class_name=class_dir.name):
                sample = next(path for path in sorted(class_dir.iterdir()) if path.is_file())
                with Image.open(sample) as source:
                    source.load()
                    result = predict(source, predictor)
                with Image.open(sample) as source:
                    source.load()
                    repeated_result = predict(source, predictor)
                self.assertEqual(len(result["scores"]), 4)
                self.assertTrue(all(0.0 <= score <= 1.0 for score in result["scores"].values()))
                self.assertAlmostEqual(sum(result["scores"].values()), 1.0, places=5)
                self.assertEqual(result["predicted_class"], result["highest_scoring_class"])
                self.assertEqual(result, repeated_result)

    @unittest.skipUnless(HAS_TORCH and __import__("torch").cuda.is_available(), "CUDA is not available")
    def test_real_checkpoint_can_run_on_cuda_when_available(self):
        import torch

        predictor = load_predictor(CHECKPOINT_PATH)
        predictor.model.to("cuda")
        predictor.device = torch.device("cuda")
        sample = next((PROJECT_ROOT / "data" / "tomato" / "Tomato___healthy").glob("*.JPG"))
        with Image.open(sample) as source:
            source.load()
            result = predict(source, predictor)
        self.assertEqual(len(result["scores"]), 4)
        self.assertAlmostEqual(sum(result["scores"].values()), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
