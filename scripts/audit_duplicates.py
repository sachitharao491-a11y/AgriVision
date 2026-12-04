"""Report exact and perceptual duplicates across a frozen image split.

Uses SHA-256 for byte-identical files and 64-bit horizontal dHash with a fixed
Hamming threshold of five for perceptual near-duplicates. This script is
read-only with respect to the dataset and split manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image


SPLITS = ("train", "validation", "test")
HAMMING_THRESHOLD = 5
_POPCOUNT = np.array([int(value).bit_count() for value in range(256)], dtype=np.uint8)


def _dhash(image_path: Path) -> int:
    with Image.open(image_path) as image:
        pixels = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS), dtype=np.uint8)
    bits = (pixels[:, 1:] > pixels[:, :-1]).reshape(-1)
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def _hamming(left: int, right: int) -> int:
    return (left ^ right).bit_count()


def _groups(records: list[dict], key: str) -> list[list[int]]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        grouped[str(record[key])].append(index)
    return [indices for indices in grouped.values() if len(indices) > 1]


def _near_pairs(records: list[dict]) -> list[dict]:
    """Compare dHashes in bounded vectorized blocks; omit exact byte duplicates."""
    hashes = np.asarray([record["dhash_int"] for record in records], dtype=np.uint64)
    exact = [record["sha256"] for record in records]
    result: list[dict] = []
    block_size = 128
    for start in range(0, len(records), block_size):
        end = min(start + block_size, len(records))
        xor = np.bitwise_xor(hashes[start:end, None], hashes[None, :])
        byte_view = xor.view(np.uint8).reshape(end - start, len(records), 8)
        distances = _POPCOUNT[byte_view].sum(axis=2)
        row_indices, col_indices = np.where(
            (distances <= HAMMING_THRESHOLD)
            & (np.arange(start, end)[:, None] < np.arange(len(records))[None, :])
        )
        for row, col in zip(row_indices.tolist(), col_indices.tolist()):
            if exact[start + row] == exact[col]:
                continue
            result.append({
                "left": start + row,
                "right": col,
                "hamming_distance": int(distances[row, col]),
            })
    return result


def audit(dataset_root: Path, split_manifest: Path) -> dict:
    manifest = json.loads(split_manifest.read_text(encoding="utf-8"))
    split_lists = manifest.get("splits", {})
    if set(split_lists) != set(SPLITS):
        raise ValueError("Split manifest must contain train, validation, and test lists.")
    records: list[dict] = []
    seen: set[str] = set()
    root = dataset_root.resolve()
    for split_name in SPLITS:
        for relative in split_lists[split_name]:
            if relative in seen:
                raise ValueError(f"File appears in multiple splits: {relative}")
            seen.add(relative)
            path = (root / relative).resolve()
            if root not in path.parents:
                raise ValueError(f"Split path escapes dataset root: {relative}")
            sha = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    sha.update(chunk)
            records.append({
                "path": relative.replace("\\", "/"),
                "class": Path(relative).parts[0],
                "split": split_name,
                "sha256": sha.hexdigest(),
                "dhash_int": _dhash(path),
            })

    exact_groups = _groups(records, "sha256")
    exact_serialized = []
    exact_cross = []
    exact_class_counts: Counter = Counter()
    for indices in exact_groups:
        members = [{key: records[index][key] for key in ("path", "class", "split", "sha256")} for index in indices]
        group = {"members": members, "splits": sorted({item["split"] for item in members})}
        exact_serialized.append(group)
        if len(group["splits"]) > 1:
            exact_cross.append(group)
        for class_name in {item["class"] for item in members}:
            exact_class_counts[class_name] += 1

    near_edges = _near_pairs(records)
    parent = list(range(len(records)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for edge in near_edges:
        a, b = find(edge["left"]), find(edge["right"])
        if a != b:
            parent[b] = a
    near_members: dict[int, set[int]] = defaultdict(set)
    for edge in near_edges:
        near_members[find(edge["left"])].update((edge["left"], edge["right"]))
    near_groups = []
    near_cross_groups = []
    near_class_counts: Counter = Counter()
    for indices in near_members.values():
        members = [
            {key: records[index][key] for key in ("path", "class", "split", "sha256", "dhash_int")}
            for index in sorted(indices)
        ]
        group = {"members": members, "splits": sorted({item["split"] for item in members})}
        near_groups.append(group)
        if len(group["splits"]) > 1:
            near_cross_groups.append(group)
        for class_name in {item["class"] for item in members}:
            near_class_counts[class_name] += 1

    split_pair_counts: Counter = Counter()
    class_near_counts: Counter = Counter()
    cross_near_examples = []
    serialized_pairs = []
    for edge in near_edges:
        left, right = records[edge["left"]], records[edge["right"]]
        pair = {
            "left": {key: left[key] for key in ("path", "class", "split", "sha256")},
            "right": {key: right[key] for key in ("path", "class", "split", "sha256")},
            "hamming_distance": edge["hamming_distance"],
        }
        serialized_pairs.append(pair)
        if left["split"] != right["split"]:
            split_pair_counts[" vs ".join(sorted((left["split"], right["split"]))) ] += 1
            for class_name in {left["class"], right["class"]}:
                class_near_counts[class_name] += 1
            cross_near_examples.append(pair)
    cross_near_examples.sort(key=lambda pair: (
        pair["hamming_distance"], pair["left"]["path"], pair["right"]["path"]
    ))

    class_names = sorted(set(item["class"] for item in records))
    return {
        "dataset_root": str(dataset_root),
        "split_manifest": str(split_manifest),
        "image_count": len(records),
        "threshold": {"algorithm": "64-bit horizontal dHash", "maximum_hamming_distance": HAMMING_THRESHOLD},
        "summary": {
            "exact_duplicate_groups": len(exact_groups),
            "exact_cross_split_groups": len(exact_cross),
            "near_duplicate_pairs": len(near_edges),
            "near_duplicate_groups": len(near_groups),
            "near_cross_split_pairs": len(cross_near_examples),
            "near_cross_split_groups": len(near_cross_groups),
            "near_cross_split_pair_counts": dict(sorted(split_pair_counts.items())),
            "per_class": {
                name: {
                    "exact_duplicate_groups": exact_class_counts[name],
                    "near_duplicate_groups": near_class_counts[name],
                    "near_cross_split_pairs": class_near_counts[name],
                }
                for name in class_names
            },
        },
        "exact_duplicate_groups": exact_serialized,
        "exact_cross_split_groups": exact_cross,
        "near_duplicate_groups": near_groups,
        "near_duplicate_pairs": serialized_pairs,
        "five_example_cross_split_near_duplicate_pairs": cross_near_examples[:5],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("data/tomato"))
    parser.add_argument("--split-manifest", type=Path, default=Path("data/splits.json"))
    parser.add_argument("--output", type=Path, default=Path("reports/duplicate_audit.json"))
    args = parser.parse_args()
    result = audit(args.dataset_root, args.split_manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))
    print(f"Full report: {args.output} ({args.output.stat().st_size} bytes)")
    print("Example cross-split near-duplicate pairs:")
    for pair in result["five_example_cross_split_near_duplicate_pairs"]:
        print(
            f"  d={pair['hamming_distance']} | {pair['left']['split']}:{pair['left']['path']}"
            f" <> {pair['right']['split']}:{pair['right']['path']}"
        )


if __name__ == "__main__":
    main()
