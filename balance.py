"""
Balances the number of EEG windows across diagnostic groups (AD, CN, FTD)
for the TRAINING SPLIT ONLY using the SMOTE algorithm.
This version processes ONLY the Inception (299px) image folder.
"""

import os
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image
from imblearn.over_sampling import SMOTE

# --- Constants & Settings ---
DEFAULT_FEATURES_ROOT = "/home/user/siraj/Project (2)-001/Project/features"
OUT_MANIFEST_SUFFIX = "_balanced_smote.csv"
SEED = 42

# --- Image Generation Settings ---
PRE_RESIZE_WIDTH = 64
RGB_USE_LOG_POWER = True
RGB_USE_RELATIVE_POWER = True
RGB_SOFTMAX_TAU = 0.5
RGB_BRIGHT_PCT = (10, 90)
RGB_BRIGHT_RANGE = (0.4, 1.0)


# --- Helper Functions ---
def _softmax(x, tau=1.0, axis=-1):
    z = (x - np.max(x, axis=axis, keepdims=True)) / max(tau, 1e-6)
    e = np.exp(z)
    return e / (np.sum(e, axis=axis, keepdims=True) + 1e-12)


def _robust_scale_1d(v, pct=RGB_BRIGHT_PCT, out_range=RGB_BRIGHT_RANGE):
    lo = np.percentile(v, pct[0])
    hi = np.percentile(v, pct[1])
    if hi <= lo:
        return np.full_like(v, out_range[0])
    t = np.clip((v - lo) / (hi - lo), 0.0, 1.0)
    return out_range[0] + t * (out_range[1] - out_range[0])


def rgb_from_bands(bandpower_5, eps=1e-12):
    X = bandpower_5.astype(np.float32)
    total = X.sum(axis=1) + eps
    if RGB_USE_LOG_POWER:
        X = np.log10(X + eps)
        X = X - X.min(axis=1, keepdims=True)
    if RGB_USE_RELATIVE_POWER:
        X = X / (X.sum(axis=1, keepdims=True) + eps)
    # Map δ+θ → Red, α → Green, β+γ → Blue
    C = np.stack([X[:, 0] + X[:, 1], X[:, 2], X[:, 3] + X[:, 4]], axis=1)
    P = _softmax(C, tau=RGB_SOFTMAX_TAU, axis=1)
    bright = _robust_scale_1d(total)
    rgb = P * bright[:, None]
    return np.clip(rgb, 0.0, 1.0)


def make_band_rgb_image(rgb_modes: np.ndarray, final_size: int) -> Image.Image:
    arr = np.repeat(rgb_modes[:, None, :], repeats=PRE_RESIZE_WIDTH, axis=1)
    x = (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
    img = Image.fromarray(x, mode="RGB")
    return img.resize((final_size, final_size), resample=Image.BICUBIC)


# --- Main Balancing Function ---
def process_manifest(manifest_path: Path, features_root: Path):
    print(f"\n[INFO] Using manifest: {manifest_path}")
    df = pd.read_csv(manifest_path)
    image_size = 299
    print(f"[INFO] Detected image size: {image_size}x{image_size}")

    # --- Isolate training data ---
    train_df = df[df['split'] == 'train'].copy()
    val_test_df = df[df['split'] != 'train'].copy()

    print("[INFO] Loading numerical features for the TRAINING set...")
    all_features, all_labels = [], []

    for subject, group in train_df.groupby('subject'):
        row = group.iloc[0]
        subj_str = str(row["subject"]).zfill(3)
        npz_path_str = f"{subj_str}_{row['task']}_{row['label']}_ALL_tfeats.npz"
        npz_path = features_root / npz_path_str

        if not npz_path.exists():
            print(f"[WARN] Could not find feature file: {npz_path}. Skipping subject {subject}.")
            continue

        features = np.load(npz_path)
        mode_bandpower = features['mode_bandpower']

        train_windows_indices = group['window_idx'].values
        all_features.append(mode_bandpower[train_windows_indices])
        all_labels.extend([row['label']] * len(train_windows_indices))

    if not all_features:
        raise RuntimeError("Failed to load any feature files. Please check the paths and filenames.")

    X_train = np.concatenate(all_features, axis=0)
    y_train = np.array(all_labels)
    n_samples, k_modes, n_bands = X_train.shape
    X_train_flat = X_train.reshape(n_samples, k_modes * n_bands)

    print("\n[INFO] Original training set counts:")
    print(pd.Series(y_train).value_counts())

    # --- Apply SMOTE ---
    print("\n[INFO] Applying SMOTE to the training data...")
    min_class_count = pd.Series(y_train).value_counts().min()
    k_neighbors = min(3, min_class_count - 1)
    if k_neighbors < 1:
        print(f"[WARN] Smallest class has only {min_class_count} samples. Cannot apply SMOTE. Exiting.")
        return

    smote = SMOTE(random_state=SEED, k_neighbors=k_neighbors)
    X_resampled_flat, y_resampled = smote.fit_resample(X_train_flat, y_train)

    print("\n[INFO] Resampled training set counts:")
    print(pd.Series(y_resampled).value_counts())

    # --- Generate and Save Synthetic Images ---
    num_original = len(X_train_flat)
    num_synthetic = len(X_resampled_flat) - num_original

    if num_synthetic == 0:
        print("[INFO] No new samples were generated. The dataset might already be balanced.")
    else:
        print(f"[INFO] Generating and saving {num_synthetic} new synthetic images...")

    synthetic_features_flat = X_resampled_flat[num_original:]
    synthetic_labels = y_resampled[num_original:]
    synthetic_features = synthetic_features_flat.reshape(-1, k_modes, n_bands)

    new_manifest_rows = []
    image_dir_root = manifest_path.parent

    for i in range(num_synthetic):
        feature_vec = synthetic_features[i]
        label = synthetic_labels[i]
        synth_subject_id = f"synth_{label}_{i:04d}"

        rgb_modes = rgb_from_bands(feature_vec)
        img = make_band_rgb_image(rgb_modes, final_size=image_size)

        out_dir = image_dir_root / "train" / label / f"sub-{synth_subject_id}"
        out_dir.mkdir(parents=True, exist_ok=True)
        filename = f"{synth_subject_id}_eyesclosed_{label}_train_win-{i:04d}.png"
        out_path = out_dir / filename
        img.save(out_path)

        new_manifest_rows.append({
            "subject": synth_subject_id,
            "window_idx": i,
            "split": "train",
            "label": label,
            "task": "eyesclosed",
            "image_path": out_path.as_posix(),
        })

        if (i + 1) % 500 == 0:
            print(f"      ...saved {i + 1} / {num_synthetic} images.")

    # --- Save Balanced Manifest ---
    new_rows_df = pd.DataFrame(new_manifest_rows)
    final_df = pd.concat([train_df, new_rows_df, val_test_df], ignore_index=True)
    out_manifest_name = manifest_path.stem + OUT_MANIFEST_SUFFIX
    out_path = manifest_path.parent / out_manifest_name
    final_df.to_csv(out_path, index=False)

    print(f"\n[DONE] New balanced manifest created at: {out_path}")
    print("\nFinal manifest counts per split and label:")
    print(final_df.groupby(['split', 'label']).size().unstack(fill_value=0))


# --- Main Entry Point ---
def main():
    parser = argparse.ArgumentParser(description="Balance EEG data using SMOTE (Inception 299 only).")
    parser.add_argument("--manifest", type=str, default=None,
                        help="Path to the Inception manifest CSV (optional).")
    parser.add_argument("--features_root", type=str, default=DEFAULT_FEATURES_ROOT)
    args = parser.parse_args()

    features_root = Path(args.features_root)

    # Use only Inception (299) path
    if args.manifest:
        manifest_path = Path(args.manifest)
    else:
        m299 = features_root /"stft"/ "images_rgb"/ "K9"/"inception"/"manifest_299.csv"
        if not m299.exists():
            raise FileNotFoundError("Could not find Inception (299px) manifest. Please specify with --manifest.")
        manifest_path = m299

    process_manifest(manifest_path, features_root)


if __name__ == "__main__":
    main()
