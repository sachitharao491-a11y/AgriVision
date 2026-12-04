"""Evaluation-time split file integrity checks."""

import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from agrivision.dataset import (
    create_split_hashes,
    load_or_create_split_manifest,
    verify_split_hashes,
)


CLASS_NAMES = (
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___healthy",
)


def make_dataset(root: Path) -> None:
    for class_index, class_name in enumerate(CLASS_NAMES):
        class_dir = root / class_name
        class_dir.mkdir(parents=True)
        for index in range(20):
            Image.new("RGB", (3, 3), (class_index, index, 10)).save(class_dir / f"{index:02}.png")


class SplitHashTests(unittest.TestCase):
    def test_hash_verifier_reports_changed_and_missing_files(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / "tomato"
            root.mkdir()
            make_dataset(root)
            split_path = base / "splits.json"
            hashes_path = base / "split_hashes.json"
            load_or_create_split_manifest(root, split_path)
            created = create_split_hashes(root, split_path, hashes_path)
            self.assertEqual(len(created["files"]), 80)
            self.assertTrue(verify_split_hashes(root, split_path, hashes_path)["ok"])

            changed = root / CLASS_NAMES[0] / "00.png"
            changed_relative = changed.relative_to(root).as_posix()
            Image.new("RGB", (3, 3), (255, 255, 255)).save(changed)
            missing = root / CLASS_NAMES[1] / "01.png"
            missing_relative = missing.relative_to(root).as_posix()
            missing.unlink()

            result = verify_split_hashes(root, split_path, hashes_path)
            self.assertFalse(result["ok"])
            self.assertEqual(result["changed"], [changed_relative])
            self.assertEqual(result["missing"], [missing_relative])

    def test_loader_rejects_fractions_that_do_not_match_actual_split(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / "tomato"
            root.mkdir()
            make_dataset(root)
            split_path = base / "splits.json"
            load_or_create_split_manifest(root, split_path)
            data = json.loads(split_path.read_text(encoding="utf-8"))
            data["fractions"]["train"] = 0.8
            split_path.write_text(json.dumps(data), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "fractions"):
                load_or_create_split_manifest(root, split_path)

    def test_loader_rejects_per_class_counts_that_do_not_match_fractions(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / "tomato"
            root.mkdir()
            make_dataset(root)
            split_path = base / "splits.json"
            load_or_create_split_manifest(root, split_path)
            data = json.loads(split_path.read_text(encoding="utf-8"))
            moved = data["splits"]["train"].pop()
            data["splits"]["test"].append(moved)
            split_path.write_text(json.dumps(data), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "Split counts"):
                load_or_create_split_manifest(root, split_path)


if __name__ == "__main__":
    unittest.main()
