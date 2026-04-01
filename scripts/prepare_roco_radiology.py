# Copyright 2026 the LlamaFactory team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Prepare eltorio/ROCO-radiology for LLaMA Factory multimodal SFT/eval.

This script downloads the dataset from Hugging Face, auto-detects image and
caption columns, exports images to local files, and writes ShareGPT-format JSON
files compatible with LLaMA Factory:

- data/roco_radiology_train.json
- data/roco_radiology_val.json
- data/roco_radiology_test.json

Usage:
    python scripts/prepare_roco_radiology.py
    python scripts/prepare_roco_radiology.py --max-samples 5000
"""

import argparse
import json
import os
import random
from collections.abc import Iterable
from typing import Any

from datasets import Dataset, Image, load_dataset


DEFAULT_PROMPT = "Please provide a concise radiology report for this image."


def _find_image_column(features: dict[str, Any]) -> str:
    for name, feat in features.items():
        if isinstance(feat, Image):
            return name

    for candidate in ["image", "images", "img", "pixel_values"]:
        if candidate in features:
            return candidate

    raise ValueError(f"Unable to detect image column. Available columns: {list(features.keys())}")


def _find_text_column(features: dict[str, Any]) -> str:
    candidates = [
        "caption",
        "report",
        "text",
        "description",
        "findings",
        "impression",
        "answer",
        "response",
        "output",
    ]
    for candidate in candidates:
        if candidate in features:
            return candidate

    # Fallback: choose the first non-image string-like column.
    for name, feat in features.items():
        if isinstance(feat, Image):
            continue
        dtype = getattr(feat, "dtype", None)
        if dtype in {"string", "large_string"}:
            return name

    raise ValueError(f"Unable to detect text/caption column. Available columns: {list(features.keys())}")


def _choose_seed_column(column_names: Iterable[str]) -> str:
    for candidate in ["id", "image_id", "name", "uid", "index"]:
        if candidate in column_names:
            return candidate
    return "_row_index"


def convert_split(
    split_ds: Dataset,
    split_name: str,
    image_column: str,
    text_column: str,
    image_base_dir: str,
    max_samples: int | None = None,
) -> list[dict[str, Any]]:
    os.makedirs(os.path.join(image_base_dir, split_name), exist_ok=True)
    results: list[dict[str, Any]] = []

    total = len(split_ds) if max_samples is None else min(len(split_ds), max_samples)
    for idx in range(total):
        sample = split_ds[idx]
        caption = sample.get(text_column)
        image_obj = sample.get(image_column)

        if not caption or not str(caption).strip() or image_obj is None:
            continue

        filename = f"{idx:08d}.png"
        relative_path = os.path.join("roco_radiology_images", split_name, filename)
        absolute_path = os.path.join("data", relative_path)

        # datasets image feature yields PIL.Image in decoded mode.
        image_obj.save(absolute_path)

        entry = {
            "messages": [
                {"role": "user", "content": DEFAULT_PROMPT},
                {"role": "assistant", "content": str(caption).strip()},
            ],
            "images": [relative_path],
        }
        results.append(entry)

    return results


def split_train_if_needed(train_ds: Dataset, val_ratio: float, test_ratio: float, seed: int) -> dict[str, Dataset]:
    indices = list(range(len(train_ds)))
    random.Random(seed).shuffle(indices)

    n_test = int(len(indices) * test_ratio)
    n_val = int(len(indices) * val_ratio)
    test_idx = indices[:n_test]
    val_idx = indices[n_test : n_test + n_val]
    train_idx = indices[n_test + n_val :]

    return {
        "train": train_ds.select(train_idx),
        "validation": train_ds.select(val_idx),
        "test": train_ds.select(test_idx),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", type=str, default="eltorio/ROCO-radiology")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--test-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print(f"Loading dataset: {args.repo_id}")
    dataset_dict = load_dataset(args.repo_id)
    print(f"Detected splits: {list(dataset_dict.keys())}")

    # If dataset has only train split, create validation/test from train.
    if "train" in dataset_dict and "validation" not in dataset_dict and "test" not in dataset_dict:
        print("No validation/test split found. Creating train/validation/test from train split.")
        dataset_dict = split_train_if_needed(
            dataset_dict["train"],
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
        )

    reference_split = dataset_dict["train"] if "train" in dataset_dict else next(iter(dataset_dict.values()))
    image_column = _find_image_column(reference_split.features)
    text_column = _find_text_column(reference_split.features)
    seed_column = _choose_seed_column(reference_split.column_names)
    print(f"Using columns -> image: '{image_column}', text: '{text_column}', seed/id: '{seed_column}'")

    image_base_dir = os.path.join("data", "roco_radiology_images")
    os.makedirs(image_base_dir, exist_ok=True)

    mapping = [
        ("train", "roco_radiology_train.json"),
        ("validation", "roco_radiology_val.json"),
        ("test", "roco_radiology_test.json"),
    ]

    for split_name, out_name in mapping:
        if split_name not in dataset_dict:
            print(f"Split '{split_name}' not found. Skipping.")
            continue

        rows = convert_split(
            dataset_dict[split_name],
            split_name=split_name,
            image_column=image_column,
            text_column=text_column,
            image_base_dir=image_base_dir,
            max_samples=args.max_samples,
        )
        output_path = os.path.join("data", out_name)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=2)
        print(f"{split_name}: wrote {len(rows)} samples -> {output_path}")

    print("Done.")


if __name__ == "__main__":
    main()
