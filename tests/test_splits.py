"""Tests for frozen stratified train/validation/test file assignments."""

import tempfile
import unittest
from pathlib import Path

from PIL import Image

from agrivision.dataset import load_or_create_split_manifest


class SplitManifestTests(unittest.TestCase):
    def _make_dataset(self, root: Path) -> None:
        for class_name in (
            "Tomato___Bacterial_spot",
            "Tomato___Early_blight",
            "Tomato___Late_blight",
            "Tomato___healthy",
        ):
            class_dir = root / class_name
            class_dir.mkdir(parents=True)
            for index in range(20):
                Image.new("RGB", (2, 2), (index, 10, 20)).save(class_dir / f"{index:02}.png")

    def test_three_splits_are_disjoint_stratified_and_reproducible(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "tomato"
            root.mkdir()
            self._make_dataset(root)
            manifest_path = Path(directory) / "splits.json"

            first = load_or_create_split_manifest(root, manifest_path, seed=18)
            second = load_or_create_split_manifest(root, manifest_path, seed=999)
            splits = first["splits"]

            self.assertEqual(
                first["class_to_idx"],
                {
                    "Tomato___Bacterial_spot": 0,
                    "Tomato___Early_blight": 1,
                    "Tomato___Late_blight": 2,
                    "Tomato___healthy": 3,
                },
            )

            self.assertEqual(splits, second["splits"])
            self.assertFalse(set(splits["train"]) & set(splits["validation"]))
            self.assertFalse(set(splits["train"]) & set(splits["test"]))
            self.assertFalse(set(splits["validation"]) & set(splits["test"]))
            self.assertEqual(sum(map(len, splits.values())), 80)
            for split_name, files in splits.items():
                with self.subTest(split=split_name):
                    self.assertEqual(
                        {Path(relative).parts[0] for relative in files},
                        set(first["class_to_idx"]),
                    )
                    self.assertEqual(len(files), 80 * first["fractions"][split_name])

    def test_dataset_file_changes_do_not_silently_reassign_test(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "tomato"
            root.mkdir()
            self._make_dataset(root)
            manifest_path = Path(directory) / "splits.json"
            load_or_create_split_manifest(root, manifest_path, seed=42)
            Image.new("RGB", (2, 2)).save(root / "Tomato___Bacterial_spot" / "new.png")

            with self.assertRaisesRegex(ValueError, "differ from the frozen split manifest"):
                load_or_create_split_manifest(root, manifest_path, seed=42)


if __name__ == "__main__":
    unittest.main()
