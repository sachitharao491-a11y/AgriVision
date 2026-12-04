"""Evaluation preflight tests; they do not generate model predictions or metrics."""

import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

from PIL import Image

from agrivision.model import DEFAULT_IMAGE_SIZE, NUM_CLASSES
from evaluate import _check_test_isolation, _validate_checkpoint, evaluate


CLASS_TO_IDX = {
    "Tomato___Bacterial_spot": 0,
    "Tomato___Early_blight": 1,
    "Tomato___Late_blight": 2,
    "Tomato___healthy": 3,
}
MODEL_CONFIG = {
    "architecture": "mobilenet_v2",
    "num_classes": NUM_CLASSES,
    "image_size": DEFAULT_IMAGE_SIZE,
    "pretrained_weights": "MobileNet_V2_Weights.DEFAULT",
    "frozen_feature_extractor": True,
}


class EvaluationPreflightTests(unittest.TestCase):
    def test_missing_checkpoint_stops_before_creating_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            results = root / "results"
            args = Namespace(
                checkpoint=root / "missing.pth",
                test_root=root / "test",
                results_dir=results,
                batch_size=8,
                device="cpu",
            )
            with self.assertRaisesRegex(FileNotFoundError, "Trained checkpoint not found"):
                evaluate(args)
            self.assertFalse(results.exists())

    def test_checkpoint_mapping_requires_four_unique_indices(self):
        checkpoint = {
            "model_state_dict": {},
            "class_to_idx": CLASS_TO_IDX,
            "model_config": MODEL_CONFIG,
            "training_config": {},
            "dataset_manifest": {"algorithm": "sha256", "images": {"train.jpg": {"sha256": "a" * 64}}},
        }
        mapping, config = _validate_checkpoint(checkpoint)
        self.assertEqual(mapping, CLASS_TO_IDX)
        self.assertEqual(config, MODEL_CONFIG)

        checkpoint["class_to_idx"] = {**CLASS_TO_IDX, "Tomato___healthy": 2}
        with self.assertRaisesRegex(ValueError, "indices"):
            _validate_checkpoint(checkpoint)

    def test_duplicate_content_is_rejected_as_test_leakage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dev_root = root / "development"
            test_root = root / "held_out"
            test_class = test_root / "Tomato___healthy"
            dev_root.mkdir()
            test_class.mkdir(parents=True)
            image_path = test_class / "leaf.png"
            Image.new("RGB", (8, 8), color=(30, 120, 40)).save(image_path)
            import hashlib

            image_hash = hashlib.sha256(image_path.read_bytes()).hexdigest()
            checkpoint = {
                "training_config": {"dataset_root": str(dev_root)},
                "dataset_manifest": {
                    "algorithm": "sha256",
                    "images": {
                        "Tomato___healthy/development-copy.png": {"sha256": image_hash},
                        "Tomato___healthy/duplicate-copy.png": {"sha256": image_hash},
                    },
                },
            }
            with self.assertRaisesRegex(ValueError, "not independent"):
                _check_test_isolation(test_root, checkpoint)


if __name__ == "__main__":
    unittest.main()
