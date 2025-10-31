# src/01_prepare.py
"""
Prepare subject list from BIDS EEG dataset:
- Load subjects and labels (from participants.tsv or folder scan).
- Attach standard 10–20 montage and resample EEG (optional).
- Create stratified train/val/test split and save as CSV.

Usage:
    python src/01_prepare.py
"""

import os
import sys
import pandas as pd
import numpy as np
import mne
from mne_bids import BIDSPath, read_raw_bids
from sklearn.model_selection import train_test_split

# ----------------- USER SETTINGS -----------------
BIDS_ROOT = r"/home/user/siraj/Project (2)-001/Project/data/ds004504/derivatives"
LABEL_COLUMN = "Group"                                    # Column in participants.tsv for labels
OUT_SPLIT_CSV = os.path.join(os.path.dirname(__file__), '..', 'splits', 'subject_split.csv')
RESAMPLE_SF = 250.0                                       # Target sampling frequency (Hz). None → skip
# Map short codes in participants.tsv to full diagnostic labels
GROUP_TO_LABEL = {"A": "AD", "C": "CN", "F": "FTD"}
# -------------------------------------------------

def find_subjects_from_participants(bids_root, participants_fn="participants.tsv", label_col=LABEL_COLUMN):
    """
    Try to extract subject IDs and labels from participants.tsv file.
    """
    pth = os.path.join(os.path.dirname(bids_root), participants_fn)
    if os.path.exists(pth):
        # Load participants.tsv (TSV/CSV auto-detected)
        df = pd.read_csv(pth, sep=None, engine='python')
        if label_col not in df.columns:
            raise ValueError(f"Label column '{label_col}' not found in {pth}. Columns: {df.columns.tolist()}")

        subjects = []
        labels = {}
        # Iterate over rows
        for _, row in df.iterrows():
            # Subject ID in BIDS is usually "sub-XXX"
            pid = str(row.get('participant_id', row.get('participant', ''))).strip()
            if pid == '':
                continue
            sid = pid.replace('sub-', '')  # normalize (remove prefix)
            subjects.append(sid)

            # Map label (A→AD, etc.)
            original_label = row[label_col]
            labels[sid] = GROUP_TO_LABEL.get(original_label, "Unknown")
        return sorted(subjects), labels
    return None, None


def find_subjects_by_folder(bids_root):
    """
    Fallback: detect subjects from folder structure (sub-XXX folders).
    """
    if not os.path.exists(bids_root):
        raise FileNotFoundError(f"BIDS root not found: {bids_root}")
    subs = [entry.replace('sub-', '') for entry in os.listdir(bids_root) if entry.startswith('sub-')]
    return sorted(subs)


def set_montage_on_raw(raw, montage):
    """
    Attach standard EEG montage to raw object.
    """
    try:
        raw.set_montage(montage, on_missing='warn')
    except Exception as e:
        print("Warning: set_montage failed:", e)
    return raw


def main():
    # ----------------- STEP 1: Load subjects -----------------
    subjects, labels_map = find_subjects_from_participants(BIDS_ROOT)
    if subjects and labels_map:
        print(f"Loaded {len(subjects)} subjects from participants.tsv")
    else:
        # Fallback to folder scan if no participants.tsv
        print("participants.tsv not found or incomplete. Falling back to folder scan for sub-* folders.")
        subjects = find_subjects_by_folder(BIDS_ROOT)
        if not subjects:
            raise RuntimeError(f"No subjects found under {BIDS_ROOT}. Check the path or BIDS structure.")
        labels_map = {s: "Unknown" for s in subjects}
        print(f"Found {len(subjects)} subjects by scanning folders: first few -> {subjects[:6]}")

    # ----------------- STEP 2: Quick EEG montage check -----------------
    montage = mne.channels.make_standard_montage('standard_1020')
    bad_subjects = []

    # Only test first 5 subjects to verify loading
    for subj in subjects:
        eeg_path = os.path.join(BIDS_ROOT, f"sub-{subj}", "eeg", f"sub-{subj}_task-eyesclosed_eeg.set")
        if os.path.exists(eeg_path):
            try:
                raw = mne.io.read_raw_eeglab(eeg_path, preload=True)  # load EEGLAB .set file
                raw.set_montage(montage)                              # attach electrode positions
                raw.pick_types(eeg=True)                              # keep EEG channels only
                if RESAMPLE_SF:                                       # optional resampling
                    raw.resample(RESAMPLE_SF, npad='auto')
                print(f"Loaded subject {subj}")
            except Exception as e:
                print(f"Warning: problem loading subject {subj}: {e}")
                bad_subjects.append(subj)
        else:
            print(f"File not found for subject {subj}")

    # ----------------- STEP 3: Stratified train/val/test split -----------------
    # Build DataFrame: subject + label
    sub_df = pd.DataFrame({
        "subject": subjects,
        "label": [labels_map[s] for s in subjects]
    })
    sub_df['label'] = sub_df['label'].astype(str)

    # Split: 70% train, 15% val, 15% test (stratified by label)
    train_df, temp_df = train_test_split(sub_df, test_size=0.30, stratify=sub_df['label'], random_state=42)
    val_df, test_df = train_test_split(temp_df, test_size=0.50, stratify=temp_df['label'], random_state=42)

    # Add split column
    train_df = train_df.assign(split='train')
    val_df = val_df.assign(split='val')
    test_df = test_df.assign(split='test')

    # Concatenate all splits
    all_splits = pd.concat([train_df, val_df, test_df], ignore_index=True)

    # ----------------- STEP 4: Save split to CSV -----------------
    out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'splits'))
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.abspath(OUT_SPLIT_CSV)
    all_splits.to_csv(out_csv, index=False)

    # Print summary
    print(f"Saved subject split CSV to: {out_csv}")
    print(all_splits.groupby(['split', 'label']).size())
    print("Example rows:\n", all_splits.head())

if __name__ == "__main__":
    main()

