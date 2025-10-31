# src/08_consolidate_and_augment.py
"""
Consolidates the final dataset by copying original/SMOTE images and adding
augmented versions of the training set into a single, clean directory structure.
It produces one final manifest file pointing to all images in this new location.
"""

import os
import argparse
import random
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

# --- Augmentation Functions (copied from previous script) ---
SEED = 1337
CUTOUT_PROB = 0.5
NOISE_PROB = 0.5
CUTOUT_N_HOLES = (1, 4)
CUTOUT_REL_SIZE = (0.02, 0.10)
CUTOUT_FILL = "mean"
NOISE_SIGMA_RANGE = (0.01, 0.05)

def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)

def _as_float01(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGB")).astype(np.float32) / 255.0

def _to_uint8_img(arr01: np.ndarray) -> Image.Image:
    x = (np.clip(arr01, 0.0, 1.0) * 255.0).astype(np.uint8)
    return Image.fromarray(x, mode="RGB")

def augment_cutout(arr: np.ndarray) -> np.ndarray:
    if random.random() > CUTOUT_PROB: return arr
    H, W, _ = arr.shape
    out = arr.copy()
    n_holes = random.randint(CUTOUT_N_HOLES[0], CUTOUT_N_HOLES[1])
    for _ in range(n_holes):
        area = random.uniform(CUTOUT_REL_SIZE[0], CUTOUT_REL_SIZE[1]) * H * W
        r = random.uniform(0.5, 2.0)
        h = int(np.sqrt(area / r))
        w = int(np.sqrt(area * r))
        if h < 1 or w < 1: continue
        y1 = random.randint(0, max(0, H - h))
        x1 = random.randint(0, max(0, W - w))
        fill_val = arr[y1:y1+h, x1:x1+w, :].mean() if CUTOUT_FILL == "mean" else 0.0
        out[y1:y1+h, x1:x1+w, :] = fill_val
    return out

def augment_noise(arr: np.ndarray) -> np.ndarray:
    if random.random() > NOISE_PROB: return arr
    sigma = random.uniform(NOISE_SIGMA_RANGE[0], NOISE_SIGMA_RANGE[1])
    noise = np.random.normal(0.0, sigma, size=arr.shape).astype(np.float32)
    return np.clip(arr + noise, 0.0, 1.0)

def augment_one(img: Image.Image) -> Image.Image:
    arr = _as_float01(img)
    arr = augment_cutout(arr)
    arr = augment_noise(arr)
    return _to_uint8_img(arr)

# --- Main Logic ---
def main():
    parser = argparse.ArgumentParser(description="Consolidate and augment the final dataset.")
    parser.add_argument("--manifest", required=True, type=str, help="Path to the balanced (original + SMOTE) manifest CSV.")
    parser.add_argument("--outdir", required=True, type=str, help="Path to the new, clean output directory for the final dataset.")
    args = parser.parse_args()

    set_seed()
    
    input_manifest_path = Path(args.manifest)
    output_root = Path(args.outdir)

    print(f"[INFO] Reading from: {input_manifest_path}")
    print(f"[INFO] Saving final consolidated dataset to: {output_root}")

    if output_root.exists():
        print(f"[WARN] Output directory already exists. It will be cleared.")
        shutil.rmtree(output_root)
        
    output_root.mkdir(parents=True)
    
    df = pd.read_csv(input_manifest_path)
    final_manifest_rows = []

    # Use tqdm for a progress bar
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Processing images"):
        # 1. Handle the original/SMOTE image
        source_path = Path(row["image_path"])
        
        # Define new path in the consolidated directory
        dest_filename = source_path.name
        dest_dir = output_root / row["split"] / row["label"] / f"sub-{row['subject']}"
        dest_dir.mkdir(parents=True, exist_ok=True)
        new_path_orig = dest_dir / dest_filename
        
        # Copy the original/SMOTE file to the new location
        shutil.copy(source_path, new_path_orig)
        
        # Add the original/SMOTE image to the final manifest
        new_row = row.to_dict()
        new_row["image_path"] = new_path_orig.as_posix()
        final_manifest_rows.append(new_row)

        # 2. Augment TRAINING images ONLY
        # This is a best practice: don't augment your validation or test sets.
        if row["split"] == "train":
            try:
                img = Image.open(new_path_orig).convert("RGB")
                aug_img = augment_one(img)
                
                # Create a new filename for the augmented version
                aug_filename = source_path.stem + "_aug.png"
                new_path_aug = dest_dir / aug_filename
                
                # Save the new augmented image
                aug_img.save(new_path_aug)
                
                # Add the augmented image to the final manifest
                aug_row = row.to_dict()
                aug_row["image_path"] = new_path_aug.as_posix()
                final_manifest_rows.append(aug_row)
            except Exception as e:
                print(f"[WARN] Could not process or augment {new_path_orig}. Error: {e}")

    # 3. Save the final manifest
    final_manifest_df = pd.DataFrame(final_manifest_rows)
    final_manifest_df = final_manifest_df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    
    output_manifest_path = output_root / "FINAL_manifest.csv"
    final_manifest_df.to_csv(output_manifest_path, index=False)

    print("\n[DONE] Successfully created the final consolidated dataset.")
    print(f"Final manifest saved to: {output_manifest_path}")
    print("\nFinal counts per split:")
    print(final_manifest_df['split'].value_counts())

if __name__ == "__main__":
    main()