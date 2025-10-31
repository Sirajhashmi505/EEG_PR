# src/02_05_graph_tfeats_all.py
"""
Steps 2-6 in one file:
2) Windowing & bands   : resample -> 8s windows (75% overlap) -> Welch PSD (1-45 Hz)
                          -> 60 log-spaced bins -> delta/theta/alpha/beta/gamma (channel-space)
3) Scalp graph & Laplacian: build from standard_1020 -> keep K non-DC modes -> save U_K
4) Graph projection     : per window, Z = U_K^T @ window (harmonic coefficients)
5) TF on coefficients   : Welch PSD (1-45 Hz) -> 60 bins + delta/theta/alpha/beta/gamma per mode
6) Image post-processing & saving (two sizes):
      - RGB per window from modes: R=(delta+theta), G=alpha, B=(beta+gamma)
      - Color crafted via softmax-sharpened proportions + brightness from total power
      - Save 224x224  -> features/images_rgb/...
      - Save 299x299  -> features/images_rgb/inception/...
      - Write manifests: manifest_224.csv, manifest_299.csv
"""

import os
import glob
import json
import numpy as np
import pandas as pd
import mne
from scipy.spatial.distance import cdist
from mne.time_frequency import psd_array_welch
from PIL import Image  # for image IO

# ----------------- USER SETTINGS -----------------
BIDS_ROOT    = "/home/user/siraj/Project (2)-001/Project/data/ds004504/derivatives"
SPLIT_CSV    = "/home/user/siraj/Project (2)-001/Project/splits/subject_split.csv"
FEATURES_DIR = "/home/user/siraj/Project (2)-001/Project/features"
# Task selection (if None -> auto-detect any task-*)
TASK         = 'eyesclosed'

# Signal / windowing
RESAMPLE_SF     = 250.0   # Hz; set None to skip
WIN_S           = 8.0     # seconds
OVERLAP         = 0.75    # 75% overlap -> 2 s hop at 250 Hz
NAN_FRAC_SKIP   = 0.20    # drop windows with >20% NaNs

# TF (Welch PSD)
FMIN, FMAX      = 1.0, 45.0
N_LOG_BINS      = 60

# Bands
BANDS = {"delta": (1,4), "theta": (4,8), "alpha": (8,13), "beta": (13,30), "gamma": (30,45)}
BAND_ORDER = ["delta", "theta", "alpha", "beta", "gamma"]

# Graph / Laplacian
K_NEIGHBORS      = 6        # kNN for edges
K_MODES          = 15       # choose 12 or 15
USE_NORMALIZED_L = True

# Canonical 19-channel list (enforced order)
CANON_19 = [
    "Fp1","Fp2","F7","F3","Fz","F4","F8",
    "T7","C3","Cz","C4","T8","P7","P3","Pz","P4","P8","O1","O2"
]

# Legacy label fixes
RENAME_MAP = {"T3":"T7", "T4":"T8", "T5":"P7", "T6":"P8"}

# Save channel-space features too?
SAVE_CHANNEL_FEATURES = True

# -------- Image saving (Step 6) --------
SAVE_IMAGES         = True
PRE_RESIZE_WIDTH    = 64  # width of tiny KxW image before final resize
# Two output roots:
IMAGES_DIR_224      = os.path.join(FEATURES_DIR, "images_rgb")              # 224x224
IMAGES_DIR_299      = os.path.join(FEATURES_DIR, "images_rgb", "inception") # 299x299
SAVE_TORCH_PT       = False  # optional .pt alongside PNGs

# ----- Color/contrast settings (new) -----
RGB_USE_LOG_POWER       = True      # log10 on bandpower
RGB_USE_RELATIVE_POWER  = True      # work with per-mode band proportions
RGB_NORM_KIND           = "none"    # keep crafted RGB; no further normalization here
RGB_GAMMA               = 1.0       # 1.0 = off (we keep crafted colors as-is)
RGB_SAT_BOOST           = 1.0       # 1.0 = off

# Softmax sharpening (for hue) & brightness scaling (for value)
RGB_SOFTMAX_TAU         = 0.5       # <1 sharpens color diffs; try 0.3-0.8 if needed
RGB_BRIGHT_PCT          = (10, 90)  # brightness robust scale across modes within a window
RGB_BRIGHT_RANGE        = (0.4, 1.0)# map percentile to this brightness range (min..max)
# -------------------------------------------------


# ----------------- HELPERS -----------------
def ensure_dir(p):
    os.makedirs(p, exist_ok=True); return p

def sliding_windows(data, sfreq, win_s=WIN_S, overlap=OVERLAP, nan_frac_skip=NAN_FRAC_SKIP):
    """Yield (win_idx, seg, start) over 8 s windows with 75% overlap; skip >20% NaNs."""
    win_len = int(round(win_s * sfreq))
    hop = max(1, int(round(win_len * (1 - overlap))))
    T = data.shape[1]
    if T < win_len:
        return
    starts = np.arange(0, T - win_len + 1, hop, dtype=int)
    for i, s in enumerate(starts):
        seg = data[:, s:s+win_len]
        if np.isnan(seg).mean() > nan_frac_skip:
            continue
        yield i, seg, s

def welch_psd(seg, sfreq, fmin=FMIN, fmax=FMAX):
    """Welch PSD on matrix of signals: seg (n_sig, n_samples) -> (psd, freqs)."""
    n_samples = seg.shape[1]
    n_fft = min(2048, int(2 ** np.ceil(np.log2(n_samples))))
    psd, freqs = psd_array_welch(
        seg, sfreq=sfreq, fmin=fmin, fmax=fmax,
        n_fft=n_fft, n_per_seg=n_samples, average='median', verbose=False
    )
    return psd, freqs

def log_bin_psd(psd, freqs, n_bins=N_LOG_BINS, fmin=FMIN, fmax=FMAX):
    """Average PSD into log-spaced bins over [fmin, fmax]."""
    edges = np.logspace(np.log10(fmin), np.log10(fmax), n_bins + 1)
    centers = np.sqrt(edges[:-1] * edges[1:])
    out = np.zeros((psd.shape[0], n_bins), dtype=float)
    for b in range(n_bins):
        m = (freqs >= edges[b]) & (freqs < edges[b+1])
        out[:, b] = psd[:, m].mean(axis=1) if m.any() else 0.0
    return out, centers

def canonical_bandpower(psd, freqs, order=BAND_ORDER):
    """Mean PSD in delta/theta/alpha/beta/gamma -> (n_sig, 5)."""
    feats = []
    for name in order:
        lo, hi = BANDS[name]
        m = (freqs >= lo) & (freqs < hi)
        feats.append(psd[:, m].mean(axis=1) if m.any() else np.zeros(psd.shape[0]))
    return np.stack(feats, axis=1)


# --------- RGB features (softmax hue + brightness) ----------
def _softmax(x, tau=1.0, axis=-1):
    z = (x - np.max(x, axis=axis, keepdims=True)) / max(tau, 1e-6)
    e = np.exp(z)
    return e / (np.sum(e, axis=axis, keepdims=True) + 1e-12)

def _robust_scale_1d(v, pct=(10,90), out_range=(0.4, 1.0)):
    lo = np.percentile(v, pct[0])
    hi = np.percentile(v, pct[1])
    if hi <= lo:
        return np.full_like(v, out_range[0])
    t = (v - lo) / (hi - lo)
    t = np.clip(t, 0.0, 1.0)
    return out_range[0] + t * (out_range[1] - out_range[0])

def rgb_from_bands(bandpower_5,
                   use_log=RGB_USE_LOG_POWER,
                   use_relative=RGB_USE_RELATIVE_POWER,
                   eps=1e-12):
    """
    bandpower_5 : (K, 5) for one window in order [delta, theta, alpha, beta, gamma]
    Returns rgb_modes : (K, 3) in [0..1], with strong color separation.
    Hue: softmax over (delta+theta, alpha, beta+gamma); Value: robust-scaled total power per mode.
    """
    X = bandpower_5.astype(np.float32)  # (K,5)

    # Total power per mode (for brightness "value")
    total = X.sum(axis=1) + eps

    # Optional log to spread small differences
    if use_log:
        X = np.log10(X + eps)
        X = X - X.min(axis=1, keepdims=True)  # non-negative per mode

    # Optional relative power across 5 bands (per mode)
    if use_relative:
        denom = X.sum(axis=1, keepdims=True) + eps
        X = X / denom

    # Combine to 3 channels BEFORE softmax: R=(delta+theta), G=alpha, B=(beta+gamma)
    r = X[:, 0] + X[:, 1]
    g = X[:, 2]
    b = X[:, 3] + X[:, 4]
    C = np.stack([r, g, b], axis=1)  # (K,3)

    # Sharpen color proportions with softmax temperature
    P = _softmax(C, tau=RGB_SOFTMAX_TAU, axis=1)  # (K,3), rows sum ~ 1

    # Brightness from robust total power across modes in this window
    bright = _robust_scale_1d(total, pct=RGB_BRIGHT_PCT, out_range=RGB_BRIGHT_RANGE)  # (K,)
    rgb = P * bright[:, None]  # (K,3) in [~0.4..1] per channel

    # Clip to [0,1]
    return np.clip(rgb, 0.0, 1.0)


# ----------------- GRAPH / LAPLACIAN -----------------
def standard1020_positions(names=CANON_19):
    """3D positions for channel names from standard_1020 montage."""
    montage = mne.channels.make_standard_montage('standard_1020')
    pos = montage.get_positions()['ch_pos']
    missing = [ch for ch in names if ch not in pos]
    if missing:
        raise RuntimeError(f"Missing 10-20 positions for: {missing}")
    return np.array([pos[ch] for ch in names], dtype=float)  # (N,3)

def build_geometry_basis(canon_names=CANON_19, k_neighbors=K_NEIGHBORS, K=K_MODES, normalized=USE_NORMALIZED_L):
    """Geometry graph (kNN + Gaussian) -> Laplacian -> K lowest non-DC modes."""
    P = standard1020_positions(canon_names)   # (N,3)
    D = cdist(P, P)
    sigma = np.median(D[D > 0])
    A = np.exp(-(D**2)/(2*sigma**2)); np.fill_diagonal(A, 0.0)
    # kNN pruning + symmetrize
    N = A.shape[0]
    keep = np.zeros_like(A, dtype=bool)
    for i in range(N):
        idx = np.argsort(D[i])[1:k_neighbors+1]
        keep[i, idx] = True
    A = np.maximum(A*keep, (A*keep).T)
    # Laplacian
    d = A.sum(axis=1)
    L = np.diag(d) - A
    if normalized:
        Dm12 = np.diag(1.0/np.sqrt(d + 1e-12))
        L = Dm12 @ L @ Dm12
    # Eigenvectors (ascending eigenvalues)
    evals, U = np.linalg.eigh(L)
    order = np.argsort(evals); evals, U = evals[order], U[:, order]
    if K >= U.shape[1]:
        raise ValueError(f"K={K} exceeds available non-DC modes.")
    U_K = U[:, 1:K+1]  # skip DC u0
    return U_K, evals

def reorder_to_canonical(raw, canon=CANON_19, rename_map=RENAME_MAP):
    """Rename legacy T labels and reorder to canonical 19 (raises if missing)."""
    apply_map = {k: v for k, v in rename_map.items() if k in raw.ch_names}
    if apply_map:
        raw.rename_channels(apply_map)
    raw.pick_types(eeg=True)
    present = [ch for ch in canon if ch in raw.ch_names]
    missing = [ch for ch in canon if ch not in raw.ch_names]
    if missing:
        raise RuntimeError(f"Missing required EEG channels: {missing}")
    raw.reorder_channels(present)
    return raw
# -----------------------------------------------------


# -------- Image utilities (Step 6) --------
def make_band_rgb_image(rgb_modes: np.ndarray,
                        pre_width: int,
                        final_size: int) -> Image.Image:
    """
    rgb_modes: (K,3) already in [0..1] with good color contrast.
    Create (K, pre_width, 3) stripes, convert to uint8, resize to final_size.
    """
    K = rgb_modes.shape[0]
    # repeat horizontally to get a small KxW image
    arr = np.repeat(rgb_modes[:, None, :], repeats=max(1, pre_width), axis=1)  # (K,W,3)
    # ensure [0..1], then to uint8
    x = (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
    img = Image.fromarray(x, mode="RGB")
    # final bicubic resize
    img = img.resize((final_size, final_size), resample=Image.BICUBIC)
    return img
# -----------------------------------------------------


def main():
    ensure_dir(FEATURES_DIR)

    # (Step 3) Build & save the shared graph basis U_K once
    U_K, evals = build_geometry_basis(
        canon_names=CANON_19,
        k_neighbors=K_NEIGHBORS,
        K=K_MODES,
        normalized=USE_NORMALIZED_L
    )
    np.save(os.path.join(FEATURES_DIR, f"UK_{K_MODES}.npy"), U_K)
    with open(os.path.join(FEATURES_DIR, "graph_meta.json"), "w") as f:
        json.dump({
            "canon_channels": CANON_19,
            "k_neighbors": K_NEIGHBORS,
            "K_modes": K_MODES,
            "normalized_laplacian": USE_NORMALIZED_L
        }, f, indent=2)

    # Prepare image roots & manifests
    if SAVE_IMAGES:
        ensure_dir(IMAGES_DIR_224)
        ensure_dir(IMAGES_DIR_299)
        manifest_rows_224, manifest_rows_299 = [], []

    # Subjects list
    sub_df = pd.read_csv(SPLIT_CSV)  # expects: subject, label, split

    for _, row in sub_df.iterrows():
        subj_str = str(row["subject"]).zfill(3)
        label    = str(row["label"])
        split    = str(row.get("split", "unknown"))

        # Resolve EEG path
        task_found, eeg_path = None, ""
        if TASK:
            eeg_path = os.path.join(BIDS_ROOT, f"sub-{subj_str}", "eeg",
                                    f"sub-{subj_str}_task-{TASK}_eeg.set")
            if os.path.exists(eeg_path):
                task_found = TASK
        if task_found is None:
            pattern = os.path.join(BIDS_ROOT, f"sub-{subj_str}", "eeg",
                                   f"sub-{subj_str}_task-*_eeg.set")
            matches = glob.glob(pattern)
            if not matches:
                print(f"[MISS] sub-{subj_str}: no EEG .set (pattern {pattern})"); continue
            eeg_path = matches[0]
            task_found = os.path.basename(eeg_path).split("_task-")[1].split("_")[0]

        try:
            # Load & standardize channels
            raw = mne.io.read_raw_eeglab(eeg_path, preload=True, verbose="ERROR")
            raw.set_montage('standard_1020', on_missing='warn')
            raw = reorder_to_canonical(raw, CANON_19, RENAME_MAP)  # enforce order for U_K

            # Resample iff needed (Step 2)
            sf = float(raw.info["sfreq"])
            if RESAMPLE_SF is not None and not np.isclose(sf, RESAMPLE_SF, rtol=1e-3, atol=1e-3):
                raw.resample(RESAMPLE_SF, npad='auto')
                sf = float(raw.info["sfreq"])
                print(f"[OK] sub-{subj_str} [{task_found}]: resampled to {sf:.1f} Hz")
            else:
                print(f"[OK] sub-{subj_str} [{task_found}]: sf={sf:.1f} Hz")

            data = raw.get_data()  # (N=19, T)

            # Accumulators
            ch_bp_list, ch_psd60_list = [], []
            mode_bp_list, mode_psd60_list, mode_rgb3_list = [], [], []
            F60_ref, freqs_ref = None, None

            # Per-subject image dirs
            if SAVE_IMAGES:
                subj_img_dir_224 = ensure_dir(os.path.join(IMAGES_DIR_224, split, label, f"sub-{subj_str}"))
                subj_img_dir_299 = ensure_dir(os.path.join(IMAGES_DIR_299, split, label, f"sub-{subj_str}"))

            win_counter = 0
            # (Step 2 + 4 + 5 + 6)
            for win_idx, seg, start in sliding_windows(data, sfreq=sf):
                # ---- Channel-space TF (Step 2; optional save) ----
                if SAVE_CHANNEL_FEATURES:
                    ch_psd, freqs = welch_psd(seg, sfreq=sf, fmin=FMIN, fmax=FMAX)  # (19, n_freqs)
                    if freqs_ref is None: freqs_ref = freqs
                    ch_psd60, F60 = log_bin_psd(ch_psd, freqs, n_bins=N_LOG_BINS)
                    if F60_ref is None: F60_ref = F60
                    ch_bp = canonical_bandpower(ch_psd, freqs)  # (19, 5)
                    ch_psd60_list.append(ch_psd60)
                    ch_bp_list.append(ch_bp)

                # ---- Graph projection (Step 4): Z (K, T) ----
                Z = U_K.T @ seg

                # ---- TF on harmonic coefficients (Step 5) ----
                psd_modes, freqs_m = welch_psd(Z, sfreq=sf, fmin=FMIN, fmax=FMAX)  # (K, n_freqs)
                if freqs_ref is None: freqs_ref = freqs_m
                psd60_modes, F60m   = log_bin_psd(psd_modes, freqs_m, n_bins=N_LOG_BINS)
                if F60_ref is None: F60_ref = F60m
                bp5_modes           = canonical_bandpower(psd_modes, freqs_m)      # (K, 5)

                # ---- RGB per mode for this window (new color logic) ----
                rgb3_modes          = rgb_from_bands(bp5_modes)                     # (K, 3) in [0..1]
                mode_psd60_list.append(psd60_modes)
                mode_bp_list.append(bp5_modes)
                mode_rgb3_list.append(rgb3_modes)

                # ---------- Save BOTH images (224 and 299) ----------
                if SAVE_IMAGES:
                    fn = f"{subj_str}_{task_found}_{label}_{split}_win-{win_counter:04d}.png"

                    # 224x224
                    img224 = make_band_rgb_image(rgb3_modes, pre_width=PRE_RESIZE_WIDTH, final_size=224)
                    p224 = os.path.join(subj_img_dir_224, fn)
                    img224.save(p224)

                    # 299x299
                    img299 = make_band_rgb_image(rgb3_modes, pre_width=PRE_RESIZE_WIDTH, final_size=299)
                    p299 = os.path.join(subj_img_dir_299, fn)
                    img299.save(p299)

                    # Optional .pt for both sizes
                    if SAVE_TORCH_PT:
                        try:
                            import torch
                            t224 = torch.from_numpy(np.array(img224)).permute(2,0,1).float()/255.0
                            torch.save({"image": t224, "subject": subj_str, "window_idx": int(win_counter),
                                        "split": split, "label": label, "task": task_found},
                                       p224.replace(".png", ".pt"))
                            t299 = torch.from_numpy(np.array(img299)).permute(2,0,1).float()/255.0
                            torch.save({"image": t299, "subject": subj_str, "window_idx": int(win_counter),
                                        "split": split, "label": label, "task": task_found},
                                       p299.replace(".png", ".pt"))
                        except Exception:
                            pass

                    # Manifests
                    # Normalize path separators for CSV
                    manifest_rows_224.append({
                        "subject": subj_str, "window_idx": int(win_counter), "split": split,
                        "label": label, "task": task_found, "image_path": p224.replace("\\","/")
                    })
                    manifest_rows_299.append({
                        "subject": subj_str, "window_idx": int(win_counter), "split": split,
                        "label": label, "task": task_found, "image_path": p299.replace("\\","/")
                    })
                # ---------------------------------------------------

                win_counter += 1

            # If nothing valid, skip saving arrays
            if len(mode_bp_list) == 0:
                print(f"[SKIP] sub-{subj_str} [{task_found}]: no valid windows."); continue

            # Stack arrays
            mode_bandpower = np.stack(mode_bp_list,   axis=0)  # (wins, K, 5)
            mode_psd60     = np.stack(mode_psd60_list,axis=0)  # (wins, K, 60)
            mode_rgb3      = np.stack(mode_rgb3_list, axis=0)  # (wins, K, 3)

            if SAVE_CHANNEL_FEATURES:
                ch_bandpower = np.stack(ch_bp_list,    axis=0)  # (wins, 19, 5)
                ch_psd60     = np.stack(ch_psd60_list, axis=0)  # (wins, 19, 60)
            else:
                ch_bandpower = None; ch_psd60 = None

            # Save NPZ (features)
            out_npz = os.path.join(FEATURES_DIR, f"{subj_str}_{task_found}_{label}_ALL_tfeats.npz")
            meta = {
                "subject": subj_str, "label": label, "task": task_found,
                "sfreq": sf, "win_s": WIN_S, "overlap": OVERLAP, "nan_frac_skip": NAN_FRAC_SKIP,
                "fmin": FMIN, "fmax": FMAX, "n_log_bins": N_LOG_BINS, "band_order": BAND_ORDER,
                "K_modes": K_MODES, "k_neighbors": K_NEIGHBORS, "normalized_laplacian": USE_NORMALIZED_L,
                "n_windows": int(mode_bandpower.shape[0]), "n_channels": len(CANON_19)
            }
            if SAVE_CHANNEL_FEATURES:
                np.savez_compressed(
                    out_npz,
                    ch_bandpower=ch_bandpower, ch_psd60=ch_psd60,
                    mode_bandpower=mode_bandpower, mode_psd60=mode_psd60, mode_rgb3=mode_rgb3,
                    F60=F60_ref, freqs=freqs_ref, meta=json.dumps(meta)
                )
            else:
                np.savez_compressed(
                    out_npz,
                    mode_bandpower=mode_bandpower, mode_psd60=mode_psd60, mode_rgb3=mode_rgb3,
                    F60=F60_ref, freqs=freqs_ref, meta=json.dumps(meta)
                )

            print(f"[SAVE] sub-{subj_str} [{task_found}] -> wins={meta['n_windows']} | "
                  f"channels={len(CANON_19)} | modes={K_MODES} -> {out_npz}")

        except Exception as e:
            print(f"[ERR] sub-{subj_str} [{task_found}]: {e}")

    # Write manifests
    if SAVE_IMAGES:
        man224 = os.path.join(IMAGES_DIR_224, "manifest_224.csv")
        man299 = os.path.join(IMAGES_DIR_299, "manifest_299.csv")
        pd.DataFrame(manifest_rows_224).to_csv(man224, index=False)
        pd.DataFrame(manifest_rows_299).to_csv(man299, index=False)
        print(f"[IMAGES] Wrote: {man224}")
        print(f"[IMAGES] Wrote: {man299}")


if __name__ == "__main__":
    main()
