# src/02_05_graph_tfeats_all_comb_multiK.py
# Generates TF+graph features/images for K in {6,9,12,15} using the COMBINATORIAL Laplacian.
# Outputs per-K folders:
#   features/
#     images_rgb_<K>_comb/ [224 PNGs + manifest_224.csv]
#       inception/           [299 PNGs + manifest_299.csv]
#     K<K>_comb/
#       UK_<K>_comb.npy
#       graph_meta_comb.json
#       npz/*.npz
#   recon_error_comb_overall.csv  (K, mean recon err, std, n_subjects, total_windows)
#   recon_error_comb_by_subject.csv (per-subject window-weighted recon err per K)

import os, glob, json, argparse
import numpy as np
import pandas as pd
import mne
from scipy.spatial.distance import cdist
from mne.time_frequency import psd_array_welch
from PIL import Image

# ----------------- USER SETTINGS -----------------
BIDS_ROOT = "/home/user/siraj/Project (2)-001/Project/data/ds004504/derivatives"
SPLIT_CSV = "/home/user/siraj/Project (2)-001/Project/splits/subject_split.csv"
FEATURES_DIR = "/home/user/siraj/Project (2)-001/Project/features"
TASK = "eyesclosed"

# Windowing / TF
RESAMPLE_SF = 250.0
WIN_S = 8.0
OVERLAP = 0.75
NAN_FRAC_SKIP = 0.20
FMIN, FMAX = 1.0, 45.0
N_LOG_BINS = 60

# Bands
BANDS = {"delta": (1,4), "theta": (4,8), "alpha": (8,13), "beta": (13,30), "gamma": (30,45)}
BAND_ORDER = ["delta","theta","alpha","beta","gamma"]

# Graph (COMBINATORIAL laplacian + heat-kernel weights on a kNN graph)
K_NEIGHBORS = 6
USE_NORMALIZED_L = False       # <-- combinatorial
LAPL_SUFFIX = "comb"           # for filenames

# Canonical montage
CANON_19 = ["Fp1","Fp2","F7","F3","Fz","F4","F8","T7","C3","Cz","C4","T8","P7","P3","Pz","P4","P8","O1","O2"]
RENAME_MAP = {"T3":"T7","T4":"T8","T5":"P7","T6":"P8"}

# Images
PRE_RESIZE_WIDTH = 64
SAVE_TORCH_PT = False
SAVE_CHANNEL_FEATURES = True

# Color craft
RGB_SOFTMAX_TAU = 0.5
RGB_BRIGHT_PCT = (10,90)
RGB_BRIGHT_RANGE = (0.4,1.0)
RGB_USE_LOG_POWER = True
RGB_USE_RELATIVE_POWER = True

# ----------------- HELPERS -----------------
def ensure_dir(p): os.makedirs(p, exist_ok=True); return p

def sliding_windows(data, sfreq, win_s, overlap, nan_frac_skip):
    L = int(round(win_s * sfreq))
    hop = max(1, int(round(L * (1 - overlap))))
    T = data.shape[1]
    if T < L: return
    starts = np.arange(0, T - L + 1, hop, dtype=int)
    for i, s in enumerate(starts):
        seg = data[:, s:s+L]
        if np.isnan(seg).mean() > nan_frac_skip:
            continue
        yield i, seg, s

def welch_psd(seg, sfreq, fmin, fmax):
    n_samples = seg.shape[1]
    n_fft = min(2048, int(2 ** np.ceil(np.log2(n_samples))))
    psd, freqs = psd_array_welch(seg, sfreq=sfreq, fmin=fmin, fmax=fmax,
                                 n_fft=n_fft, n_per_seg=n_samples,
                                 average='median', verbose=False)
    return psd, freqs

def log_bin_psd(psd, freqs, n_bins, fmin, fmax):
    edges = np.logspace(np.log10(fmin), np.log10(fmax), n_bins+1)
    centers = np.sqrt(edges[:-1]*edges[1:])
    out = np.zeros((psd.shape[0], n_bins), float)
    for b in range(n_bins):
        m = (freqs >= edges[b]) & (freqs < edges[b+1])
        out[:, b] = psd[:, m].mean(axis=1) if m.any() else 0.0
    return out, centers

def canonical_bandpower(psd, freqs):
    feats = []
    for name in BAND_ORDER:
        lo, hi = BANDS[name]
        m = (freqs >= lo) & (freqs < hi)
        feats.append(psd[:, m].mean(axis=1) if m.any() else np.zeros(psd.shape[0]))
    return np.stack(feats, axis=1)

def _softmax(x, tau=1.0, axis=-1):
    z = (x - np.max(x, axis=axis, keepdims=True)) / max(tau, 1e-6)
    e = np.exp(z)
    return e / (np.sum(e, axis=axis, keepdims=True) + 1e-12)

def _robust_scale_1d(v, pct=(10,90), out_range=(0.4,1.0)):
    lo = np.percentile(v, pct[0]); hi = np.percentile(v, pct[1])
    if hi <= lo: return np.full_like(v, out_range[0])
    t = (v - lo) / (hi - lo); t = np.clip(t, 0.0, 1.0)
    return out_range[0] + t*(out_range[1]-out_range[0])

def rgb_from_bands(bandpower_5, eps=1e-12):
    X = bandpower_5.astype(np.float32)
    total = X.sum(axis=1) + eps
    if RGB_USE_LOG_POWER:
        X = np.log10(X + eps)
        X = X - X.min(axis=1, keepdims=True)
    if RGB_USE_RELATIVE_POWER:
        X = X / (X.sum(axis=1, keepdims=True) + eps)
    r = X[:,0] + X[:,1]; g = X[:,2]; b = X[:,3] + X[:,4]
    C = np.stack([r,g,b], axis=1)
    P = _softmax(C, tau=RGB_SOFTMAX_TAU, axis=1)
    bright = _robust_scale_1d(total, pct=RGB_BRIGHT_PCT, out_range=RGB_BRIGHT_RANGE)
    rgb = P * bright[:, None]
    return np.clip(rgb, 0.0, 1.0)

def standard1020_positions(names):
    montage = mne.channels.make_standard_montage('standard_1020')
    pos = montage.get_positions()['ch_pos']
    missing = [ch for ch in names if ch not in pos]
    if missing: raise RuntimeError(f"Missing 10-20 positions for: {missing}")
    return np.array([pos[ch] for ch in names], float)

def build_basis_combinatorial(canon_names, k_neighbors, K):
    P = standard1020_positions(canon_names)
    D = cdist(P, P)
    sigma = np.median(D[D>0])
    A_heat = np.exp(-(D**2)/(2*sigma**2)); np.fill_diagonal(A_heat, 0.0)

    # kNN mask + symmetrize
    N = A_heat.shape[0]
    keep = np.zeros_like(A_heat, dtype=bool)
    for i in range(N):
        idx = np.argsort(D[i])[1:k_neighbors+1]
        keep[i, idx] = True
    keep = np.logical_or(keep, keep.T)
    A = A_heat * keep

    # Combinatorial Laplacian
    d = A.sum(axis=1)
    L = np.diag(d) - A

    evals, U = np.linalg.eigh(L)
    order = np.argsort(evals)
    evals, U = evals[order], U[:, order]
    if K >= U.shape[1]:
        raise ValueError(f"K={K} exceeds available non-DC modes.")
    U_K = U[:, 1:K+1]  # skip DC
    return U_K, evals

def reorder_to_canonical(raw):
    apply_map = {k:v for k,v in RENAME_MAP.items() if k in raw.ch_names}
    if apply_map: raw.rename_channels(apply_map)
    raw.pick_types(eeg=True)
    present = [ch for ch in CANON_19 if ch in raw.ch_names]
    missing = [ch for ch in CANON_19 if ch not in raw.ch_names]
    if missing: raise RuntimeError(f"Missing required EEG channels: {missing}")
    raw.reorder_channels(present)
    return raw

def make_band_rgb_image(rgb_modes, pre_width, final_size):
    arr = np.repeat(rgb_modes[:, None, :], repeats=max(1, pre_width), axis=1)  # (K,W,3)
    x = (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
    img = Image.fromarray(x, mode="RGB").resize((final_size, final_size), resample=Image.BICUBIC)
    return img

def paths_for_K(K:int):
    images_224 = os.path.join(FEATURES_DIR, f"images_rgb_{K}_{LAPL_SUFFIX}")
    images_299 = os.path.join(images_224, "inception")
    root_k = os.path.join(FEATURES_DIR, f"K{K}_{LAPL_SUFFIX}")
    npz_dir = os.path.join(root_k, "npz")
    uk_path = os.path.join(root_k, f"UK_{K}_{LAPL_SUFFIX}.npy")
    meta_path = os.path.join(root_k, "graph_meta_comb.json")
    man224 = os.path.join(images_224, "manifest_224.csv")
    man299 = os.path.join(images_299, "manifest_299.csv")
    for d in [images_224, images_299, root_k, npz_dir]: ensure_dir(d)
    return dict(images_224=images_224, images_299=images_299, npz_dir=npz_dir,
                uk_path=uk_path, meta_path=meta_path, man224=man224, man299=man299)

# ----------------- MAIN -----------------
def main():
    ap = argparse.ArgumentParser("Generate multi-K (combinatorial) features/images + recon error")
    ap.add_argument("--K-list", type=str, default="6,9,12,15", help="Comma-separated K values")
    ap.add_argument("--save-pt", action="store_true")
    args = ap.parse_args()
    global SAVE_TORCH_PT; SAVE_TORCH_PT = args.save_pt

    K_LIST = [int(x) for x in args.K_list.split(",") if x.strip()]
    K_LIST = sorted(set(K_LIST))

    ensure_dir(FEATURES_DIR)
    sub_df = pd.read_csv(SPLIT_CSV)  # subject,label,split

    # Precompute bases, prep outputs
    U_by_K, P_by_K = {}, {}
    for K in K_LIST:
        U_K, evals = build_basis_combinatorial(CANON_19, K_NEIGHBORS, K)
        U_by_K[K] = (U_K, evals)
        P = paths_for_K(K)
        P_by_K[K] = P
        np.save(P["uk_path"], U_K)
        with open(P["meta_path"], "w") as f:
            json.dump({
                "canon_channels": CANON_19,
                "k_neighbors": K_NEIGHBORS,
                "K_modes": K,
                "laplacian_type": LAPL_SUFFIX,
                "normalized_laplacian": False
            }, f, indent=2)

    # manifests & recon-error accumulators
    man224, man299 = {K: [] for K in K_LIST}, {K: [] for K in K_LIST}
    # For recon error we’ll accumulate numerator/denominator sums for window-weighted averages
    recon_accum = {K: {"num": 0.0, "den": 0.0, "n_win": 0} for K in K_LIST}
    recon_by_subj = []  # rows: {K, subject, num, den, n_win}

    for _, row in sub_df.iterrows():
        subj_str = str(row["subject"]).zfill(3)
        label = str(row["label"])
        split = str(row.get("split", "unknown"))

        # find EEG file
        task_found, eeg_path = None, ""
        if TASK:
            eeg_path = os.path.join(BIDS_ROOT, f"sub-{subj_str}", "eeg",
                                    f"sub-{subj_str}_task-{TASK}_eeg.set")
            if os.path.exists(eeg_path): task_found = TASK
        if task_found is None:
            matches = glob.glob(os.path.join(BIDS_ROOT, f"sub-{subj_str}", "eeg",
                                   f"sub-{subj_str}_task-*_eeg.set"))
            if not matches:
                print(f"[MISS] sub-{subj_str}: no EEG .set"); continue
            eeg_path = matches[0]
            task_found = os.path.basename(eeg_path).split("_task-")[1].split("_")[0]

        try:
            raw = mne.io.read_raw_eeglab(eeg_path, preload=True, verbose="ERROR")
            raw.set_montage("standard_1020", on_missing="warn")
            raw = reorder_to_canonical(raw)

            sf = float(raw.info["sfreq"])
            if RESAMPLE_SF is not None and not np.isclose(sf, RESAMPLE_SF, rtol=1e-3, atol=1e-3):
                raw.resample(RESAMPLE_SF, npad="auto"); sf = float(raw.info["sfreq"])
                print(f"[OK] sub-{subj_str} [{task_found}]: resampled to {sf:.1f} Hz")
            else:
                print(f"[OK] sub-{subj_str} [{task_found}]: sf={sf:.1f} Hz")

            data = raw.get_data()  # (19, T)

            # window accumulators shared across K for channel features
            ch_bp_list, ch_psd60_list = [], []
            F60_ref, freqs_ref = None, None

            # per-K feature collectors for NPZ and recon error per subject
            perK_bp, perK_psd60, perK_rgb3 = {K: [] for K in K_LIST}, {K: [] for K in K_LIST}, {K: [] for K in K_LIST}
            perK_num, perK_den, perK_nw = {K: 0.0 for K in K_LIST}, {K: 0.0 for K in K_LIST}, {K: 0 for K in K_LIST}

            win_counter = 0
            for win_idx, seg, start in sliding_windows(data, sf, WIN_S, OVERLAP, NAN_FRAC_SKIP):
                # Channel-space (optional)
                if SAVE_CHANNEL_FEATURES:
                    ch_psd, freqs = welch_psd(seg, sf, FMIN, FMAX)
                    if freqs_ref is None: freqs_ref = freqs
                    ch_psd60, F60 = log_bin_psd(ch_psd, freqs, N_LOG_BINS, FMIN, FMAX)
                    if F60_ref is None: F60_ref = F60
                    ch_bp = canonical_bandpower(ch_psd, freqs)
                    ch_psd60_list.append(ch_psd60)
                    ch_bp_list.append(ch_bp)

                # For each K: project, TF, RGB, recon error, image save
                for K in K_LIST:
                    U_K, _ = U_by_K[K]
                    # Projection
                    Z = U_K.T @ seg  # (K, T)

                    # Recon error (Frobenius) for this window: ||seg - U U^T seg||^2 / ||seg||^2
                    # Use small N=19 so forming P is fine:
                    P = U_K @ U_K.T          # (19,19)
                    recon = seg - (P @ seg)  # (19,T)
                    num = float((recon**2).sum())
                    den = float((seg**2).sum() + 1e-12)
                    perK_num[K] += num; perK_den[K] += den; perK_nw[K] += 1

                    # TF on modes + RGB
                    psd_modes, freqs_m = welch_psd(Z, sf, FMIN, FMAX)
                    if freqs_ref is None: freqs_ref = freqs_m
                    psd60_modes, F60m = log_bin_psd(psd_modes, freqs_m, N_LOG_BINS, FMIN, FMAX)
                    if F60_ref is None: F60_ref = F60m
                    bp5_modes = canonical_bandpower(psd_modes, freqs_m)
                    rgb3_modes = rgb_from_bands(bp5_modes)

                    perK_psd60[K].append(psd60_modes)
                    perK_bp[K].append(bp5_modes)
                    perK_rgb3[K].append(rgb3_modes)

                    # Images + manifests
                    Pk = P_by_K[K]
                    img224_dir = ensure_dir(os.path.join(Pk["images_224"], split, label, f"sub-{subj_str}"))
                    img299_dir = ensure_dir(os.path.join(Pk["images_299"], split, label, f"sub-{subj_str}"))
                    fn = f"{subj_str}_{task_found}_{label}_{split}_win-{win_counter:04d}.png"

                    img224 = make_band_rgb_image(rgb3_modes, PRE_RESIZE_WIDTH, 224)
                    p224 = os.path.join(img224_dir, fn); img224.save(p224)
                    img299 = make_band_rgb_image(rgb3_modes, PRE_RESIZE_WIDTH, 299)
                    p299 = os.path.join(img299_dir, fn); img299.save(p299)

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

                    man224[K].append({"subject": subj_str, "window_idx": int(win_counter), "split": split,
                                      "label": label, "task": task_found, "image_path": p224.replace("\\","/")})
                    man299[K].append({"subject": subj_str, "window_idx": int(win_counter), "split": split,
                                      "label": label, "task": task_found, "image_path": p299.replace("\\","/")})

                win_counter += 1

            # Save NPZ per K for this subject
            for K in K_LIST:
                if perK_nw[K] == 0: continue
                Pk = P_by_K[K]
                mode_bandpower = np.stack(perK_bp[K], axis=0)      # (wins, K, 5)
                mode_psd60 = np.stack(perK_psd60[K], axis=0)       # (wins, K, 60)
                mode_rgb3 = np.stack(perK_rgb3[K], axis=0)         # (wins, K, 3)

                if SAVE_CHANNEL_FEATURES and len(ch_bp_list) > 0:
                    ch_bandpower = np.stack(ch_bp_list, axis=0)
                    ch_psd60 = np.stack(ch_psd60_list, axis=0)
                else:
                    ch_bandpower = None; ch_psd60 = None

                out_npz = os.path.join(Pk["npz_dir"], f"{subj_str}_{task_found}_{label}_ALL_tfeats.npz")
                meta = {
                    "subject": subj_str, "label": label, "task": task_found,
                    "sfreq": sf, "win_s": WIN_S, "overlap": OVERLAP, "nan_frac_skip": NAN_FRAC_SKIP,
                    "fmin": FMIN, "fmax": FMAX, "n_log_bins": N_LOG_BINS, "band_order": BAND_ORDER,
                    "K_modes": K, "k_neighbors": K_NEIGHBORS, "laplacian_type": LAPL_SUFFIX,
                    "n_windows": int(mode_bandpower.shape[0]), "n_channels": len(CANON_19)
                }
                if SAVE_CHANNEL_FEATURES and ch_bandpower is not None:
                    np.savez_compressed(out_npz,
                        ch_bandpower=ch_bandpower, ch_psd60=ch_psd60,
                        mode_bandpower=mode_bandpower, mode_psd60=mode_psd60, mode_rgb3=mode_rgb3,
                        F60=F60_ref, freqs=freqs_ref, meta=json.dumps(meta))
                else:
                    np.savez_compressed(out_npz,
                        mode_bandpower=mode_bandpower, mode_psd60=mode_psd60, mode_rgb3=mode_rgb3,
                        F60=F60_ref, freqs=freqs_ref, meta=json.dumps(meta))

                # store per-subject recon error contribution
                recon_by_subj.append({
                    "K": K, "subject": subj_str,
                    "num": perK_num[K], "den": perK_den[K],
                    "n_windows": perK_nw[K],
                    "recon_error": perK_num[K] / max(perK_den[K], 1e-12)
                })

                # global accum
                recon_accum[K]["num"] += perK_num[K]
                recon_accum[K]["den"] += perK_den[K]
                recon_accum[K]["n_win"] += perK_nw[K]

                print(f"[SAVE] K={K} sub-{subj_str} [{task_found}] -> wins={meta['n_windows']} -> {out_npz}")

        except Exception as e:
            print(f"[ERR] sub-{subj_str} [{task_found}]: {e}")

    # Write manifests per K
    for K in K_LIST:
        Pk = P_by_K[K]
        pd.DataFrame(man224[K]).to_csv(Pk["man224"], index=False)
        pd.DataFrame(man299[K]).to_csv(Pk["man299"], index=False)
        print(f"[IMAGES] K={K} wrote: {Pk['man224']}")
        print(f"[IMAGES] K={K} wrote: {Pk['man299']}")

    # Recon error CSVs
    df_subj = pd.DataFrame(recon_by_subj)
    df_subj.to_csv(os.path.join(FEATURES_DIR, "recon_error_comb_by_subject.csv"), index=False)

    rows = []
    for K in K_LIST:
        g = df_subj[df_subj["K"]==K]
        if len(g)==0: continue
        rows.append({
            "K": K,
            "recon_error_mean": float((g["num"].sum()) / max(g["den"].sum(), 1e-12)),
            "recon_error_std": float(g["recon_error"].std(ddof=0)) if len(g)>1 else 0.0,
            "n_subjects": int(g["subject"].nunique()),
            "total_windows": int(g["n_windows"].sum())
        })
    df_overall = pd.DataFrame(rows).sort_values("K")
    out_overall = os.path.join(FEATURES_DIR, "recon_error_comb_overall.csv")
    df_overall.to_csv(out_overall, index=False)
    print("\n[RECON ERROR] (combinatorial) overall:")
    print(df_overall.to_string(index=False))
    print(f"[OK] wrote {out_overall}")

if __name__ == "__main__":
    main()