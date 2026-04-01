# Copyright 2025 the LlamaFactory team.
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

"""Prepare dz-osamu/IU-Xray dataset for LLaMA Factory multimodal fine-tuning.

Downloads the IU X-ray dataset from Hugging Face (train/val/test splits),
extracts images, and creates JSON files in sharegpt format compatible with
LLaMA Factory's multimodal training pipeline.

Usage:
    python scripts/prepare_iu_xray.py
"""

import json
import os
import zipfile

from datasets import load_dataset
from huggingface_hub import hf_hub_download


def download_images(image_dir):
    """Download and extract image.zip from the dataset repo."""
    if os.path.exists(image_dir) and len(os.listdir(image_dir)) > 0:
        print(f"Images already exist at {image_dir}, skipping download.")
        return

    print("Downloading image.zip from dz-osamu/IU-Xray...")
    zip_path = hf_hub_download(
        repo_id="dz-osamu/IU-Xray",
        filename="image.zip",
        repo_type="dataset",
    )

    print(f"Extracting images to {image_dir}...")
    os.makedirs(image_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(image_dir)
    print("Images extracted.")


def convert_split(ds_split, image_base_dir):
    """Convert a dataset split to sharegpt format for LLaMA Factory."""
    samples = []
    skipped = 0

    for sample in ds_split:
        query = sample.get("query", "")
        response = sample.get("response", "")
        image_paths = sample.get("images", [])

        if not response or not response.strip():
            skipped += 1
            continue

        # Resolve image paths: dataset has paths like "/iu_xray/image/CXR.../0.png"
        # We strip the leading "/" and prepend the local base dir
        resolved_images = []
        all_images_exist = True
        for img_path in image_paths:
            # Strip leading slash, make relative to data/iu_xray_images/
            local_path = img_path.lstrip("/")
            full_path = os.path.join(image_base_dir, local_path)
            # print("image base dir",image_base_dir,"local path",local_path)
            if not os.path.exists(full_path):
                print("Warning: image not found, skipping sample:", full_path)
                all_images_exist = False
                break
            # Store path relative to the data/ directory for LLaMA Factory
            resolved_images.append(os.path.join("iu_xray_images", local_path))

        if not all_images_exist or not resolved_images:
            skipped += 1
            continue

        entry = {
            "messages": [
                {"role": "user", "content": query},
                {"role": "assistant", "content": response.strip()},
            ],
            "images": resolved_images,
        }
        samples.append(entry)

    return samples, skipped


def main():
    image_base_dir = os.path.join("data", "iu_xray_images")

    # Step 1: Download and extract images
    download_images(image_base_dir)

    # Step 2: Load dataset splits
    print("Loading dz-osamu/IU-Xray dataset...")
    ds = load_dataset("dz-osamu/IU-Xray")
    print(f"Splits: {list(ds.keys())}")
    for split_name, split_ds in ds.items():
        print(f"  {split_name}: {len(split_ds)} samples, columns: {split_ds.column_names}")

    # Step 3: Convert each split
    for split_name, out_filename in [("train", "iu_xray_train.json"), ("test", "iu_xray_test.json")]:
        if split_name not in ds:
            print(f"Warning: split '{split_name}' not found, skipping.")
            continue

        samples, skipped = convert_split(ds[split_name], image_base_dir)
        out_path = os.path.join("data", out_filename)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(samples, f, ensure_ascii=False, indent=2)
        print(f"{split_name}: {len(samples)} samples saved to {out_path} ({skipped} skipped)")

    # Also save validation split if it exists
    if "validation" in ds:
        samples, skipped = convert_split(ds["validation"], image_base_dir)
        out_path = os.path.join("data", "iu_xray_val.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(samples, f, ensure_ascii=False, indent=2)
        print(f"validation: {len(samples)} samples saved to {out_path} ({skipped} skipped)")

    print("Done!")


if __name__ == "__main__":
    main()
