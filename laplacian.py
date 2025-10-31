# norm_engine_resume.py
# -------------------------------------------------------------------------
# Generate EEG graph-harmonic features + RGB images for K in {6,9,12,15}
# and TF engines in {stft, cwt, sst}. Uses a SYMMETRIC-NORMALIZED Laplacian.
# CWT is GPU-accelerated via grouped 1D conv with cached Morlet banks.
# SST is computed FROM the complex GPU CWT (no ssqueezepy needed).
# Resumable: skip (engine,K,subject) if NPZ already exists when --resume is used.
# -------------------------------------------------------------------------

import os, glob, json, argparse, time, math, re
import numpy as np
import pandas as pd
import mne
from scipy.spatial.distance import cdist
from mne.time_frequency import psd_array_welch
from PIL import Image

# Optional backends
try:
    import torch
    import torch.nn.functional as F
except Exception:
    torch = None
    F = None

# ----------------- USER SETTINGS -----------------
BIDS_ROOT     = "/home/user/siraj/Project (2)-001/Project/data/ds004504/derivatives"
SPLIT_CSV     = "/home/user/siraj/Project (2)-001/Project/splits/subject_split.csv"
FEATURES_DIR  = "/home/user/siraj/Project (2)-001/Project/features"
TASK          = "eyesclosed"

# Windowing / TF
RESAMPLE_SF   = 250.0
WIN_S         = 8.0
OVERLAP       = 0.75
NAN_FRAC_SKIP = 0.20
FMIN, FMAX    = 1.0, 45.0
N_LOG_BINS    = 60

# Bands
BANDS = {"delta": (1,4), "theta": (4,8), "alpha": (8,13), "beta": (13,30), "gamma": (30,45)}
BAND_ORDER = ["delta","theta","alpha","beta","gamma"]

# Graph (SYMMETRIC-NORMALIZED)
K_NEIGHBORS = 6
LAPL_SUFFIX = "norm"    # folder/tagging

# Canonical montage
CANON_19 = ["Fp1","Fp2","F7","F3","Fz","F4","F8","T7","C3","Cz","C4","T8","P7","P3","Pz","P4","P8","O1","O2"]
RENAME_MAP = {"T3":"T7","T4":"T8","T5":"P7","T6":"P8"}

# Images
PRE_RESIZE_WIDTH = 64

# Color craft
RGB_SOFTMAX_TAU    = 0.5
RGB_BRIGHT_PCT     = (10,90)
RGB_BRIGHT_RANGE   = (0.4,1.0)
RGB_USE_LOG_POWER  = True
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

# ----------------- GRAPH / LAPLACIAN -----------------
def standard1020_positions(names):
    montage = mne.channels.make_standard_montage('standard_1020')
    pos = montage.get_positions()['ch_pos']
    missing = [ch for ch in names if ch not in pos]
    if missing:
        raise RuntimeError(f"Missing 10-20 positions for: {missing}")
    return np.array([pos[ch] for ch in names], float)

def build_basis_normalized(canon_names, k_neighbors, K):
    """kNN + heat-kernel -> L_sym = D^{-1/2}(D - A)D^{-1/2}; return K non-DC eigenvectors."""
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

    # L_sym
    d = A.sum(axis=1)
    L = np.diag(d) - A
    Dm12 = np.diag(1.0/np.sqrt(d + 1e-12))
    Lsym = Dm12 @ L @ Dm12

    evals, U = np.linalg.eigh(Lsym)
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

# -------- Image util --------
def make_band_rgb_image(rgb_modes, pre_width, final_size):
    arr = np.repeat(rgb_modes[:, None, :], repeats=max(1, pre_width), axis=1)  # (K,W,3)
    x = (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
    img = Image.fromarray(x, mode="RGB").resize((final_size, final_size), resample=Image.BICUBIC)
    return img

# ----------------- Torch helpers -----------------
def _conv1d_same(x, w, groups=1):
    """conv1d with 'same' padding; falls back for older torch."""
    try:
        return F.conv1d(x, w, padding='same', groups=groups)
    except TypeError:
        L = w.shape[-1]
        pad = (L - 1) // 2
        y = F.conv1d(x, w, padding=pad, groups=groups)
        if (L % 2) == 0:
            y = y[..., :-1]
        return y

# ----------------- TF ENGINES -----------------
def stft_power_modes(Z, sf, device=None):
    """Z: (K,T) -> (K, n_freq) power spectrum via STFT averaged over time."""
    K, T = Z.shape
    n_fft = min(1024, 2**int(np.ceil(np.log2(T))))
    hop = max(1, n_fft//4)

    if torch is not None and device is not None and getattr(device, 'type', None) == 'cuda':
        x = torch.tensor(Z, dtype=torch.float32, device=device)
        window = torch.hann_window(n_fft, device=device)
        spec = torch.stft(x, n_fft=n_fft, hop_length=hop, win_length=n_fft,
                          window=window, return_complex=True, center=True)
        power = (spec.real**2 + spec.imag**2).mean(dim=-1)  # (K, n_freq)
        power = power.detach().cpu().numpy()
    else:
        from numpy.fft import rfft
        win = np.hanning(n_fft)[None, :]
        frames = []
        for start in range(0, T - n_fft + 1, hop):
            seg = Z[:, start:start+n_fft] * win
            Fp = np.abs(rfft(seg, axis=1))**2
            frames.append(Fp)
        if not frames:
            Fp = np.abs(rfft(Z * np.hanning(T)[None, :], axis=1))**2
            frames = [Fp]
        power = np.stack(frames, axis=0).mean(axis=0)

    freqs = np.fft.rfftfreq(n_fft, d=1.0/sf)
    m = (freqs >= FMIN) & (freqs <= FMAX)
    return power[:, m], freqs[m]

# ---- GPU-accelerated CWT via grouped conv1d (cached Morlet banks) ----
_CWT_BANK_CACHE = {}

def _cycles_key(cycles):
    if isinstance(cycles, (list, tuple)): return (float(cycles[0]), float(cycles[1]))
    return float(cycles)

def _morlet_kernel_time_torch(f_hz: float, sf: float, cycles, T: int, dtype=torch.float32):
    if isinstance(cycles, (tuple, list)):
        c_lo, c_hi = float(cycles[0]), float(cycles[1])
        alpha = (f_hz - FMIN) / max(FMAX - FMIN, 1e-6)
        n_cyc = c_lo*(1.0 - alpha) + c_hi*alpha
    else:
        n_cyc = float(cycles)
    sigma_t = n_cyc / (2*np.pi*f_hz)
    half_w  = int(np.ceil(4*sigma_t*sf))
    L = min(2*half_w+1, T if T % 2 == 1 else T-1)
    L = max(L, 3)
    t = torch.linspace(-(L//2), (L//2), L, dtype=dtype) / sf
    carrier = torch.exp(2j*np.pi*torch.as_tensor(f_hz, dtype=dtype)*t)
    gauss   = torch.exp(-0.5*(t/(sigma_t+1e-12))**2)
    w = carrier * gauss
    w = w / torch.sqrt((w.real**2 + w.imag**2).sum())
    return w

def _get_cwt_bank(T:int, sf:float, n_freqs:int, cycles):
    if torch is None:
        raise RuntimeError("PyTorch required for CWT/SST.")
    key = (int(T), float(sf), int(n_freqs), _cycles_key(cycles))
    if key in _CWT_BANK_CACHE:
        return _CWT_BANK_CACHE[key]
    freqs = torch.logspace(np.log10(FMIN), np.log10(FMAX), n_freqs, dtype=torch.float32)
    kernels = [ _morlet_kernel_time_torch(float(fi), sf, cycles, T) for fi in freqs.tolist() ]
    Lmax = max(w.numel() for w in kernels)
    Wr, Wi = [], []
    for w in kernels:
        padL = (Lmax - w.numel()) // 2
        padR = Lmax - w.numel() - padL
        wr = F.pad(w.real, (padL, padR))
        wi = F.pad(w.imag, (padL, padR))
        Wr.append(wr); Wi.append(wi)
    Wr = torch.stack(Wr, dim=0)  # (n_freqs, Lmax)
    Wi = torch.stack(Wi, dim=0)
    _CWT_BANK_CACHE[key] = (freqs, Wr, Wi, Lmax)
    return _CWT_BANK_CACHE[key]

def cwt_power_modes(Z, sf, device=None, n_freqs=64, cycles=(2.0, 6.0)):
    """GPU-accelerated CWT power. Z: (K, T) -> (K, n_freqs) power and freqs (numpy)."""
    if torch is None:
        raise RuntimeError("PyTorch not available for GPU CWT.")
    if isinstance(Z, np.ndarray):
        x = torch.from_numpy(Z.astype(np.float32))
    else:
        x = Z.to(torch.float32)
    K, T = x.shape
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    freqs, Wr, Wi, Lmax = _get_cwt_bank(T, sf, n_freqs, cycles)
    freqs = freqs.to(device)
    Wr = Wr.to(device); Wi = Wi.to(device)
    x = x.to(device).unsqueeze(0)  # (1, K, T)

    # replicate bank for K groups
    Wr_g = Wr.unsqueeze(1).repeat(K, 1, 1).reshape(K*n_freqs, 1, Lmax)
    Wi_g = Wi.unsqueeze(1).repeat(K, 1, 1).reshape(K*n_freqs, 1, Lmax)

    y_r = _conv1d_same(x, Wr_g, groups=K)  # (1, K*n_freqs, T)
    y_i = _conv1d_same(x, Wi_g, groups=K)
    power = (y_r**2 + y_i**2).mean(dim=2).view(K, n_freqs)  # (K, n_freqs)
    return power.detach().cpu().numpy(), freqs.detach().cpu().numpy()

# ---- Complex CWT and SST (from CWT) ----
def cwt_complex_torch(Z, sf, device=None, n_freqs=64, cycles=(2.0,6.0)):
    """Return complex CWT and its time-derivative for SST."""
    if isinstance(Z, np.ndarray):
        x = torch.from_numpy(Z.astype(np.float32))
    else:
        x = Z.to(torch.float32)
    K, T = x.shape
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    freqs, Wr, Wi, Lmax = _get_cwt_bank(T, sf, n_freqs, cycles)
    freqs = freqs.to(device)
    Wr = Wr.to(device); Wi = Wi.to(device)
    x = x.to(device).unsqueeze(0)

    Wr_g = Wr.unsqueeze(1).repeat(K, 1, 1).reshape(K*n_freqs, 1, Lmax)
    Wi_g = Wi.unsqueeze(1).repeat(K, 1, 1).reshape(K*n_freqs, 1, Lmax)
    y_r = _conv1d_same(x, Wr_g, groups=K)
    y_i = _conv1d_same(x, Wi_g, groups=K)
    Wc  = torch.complex(y_r.squeeze(0), y_i.squeeze(0)).view(K, n_freqs, -1)

    diff = torch.tensor([[-0.5, 0.0, 0.5]], dtype=torch.float32, device=device).view(1,1,3)
    diff = diff * float(sf)
    WF = K * n_freqs
    Wc_r = Wc.real.reshape(1, WF, -1)
    Wc_i = Wc.imag.reshape(1, WF, -1)
    dWr = _conv1d_same(Wc_r, diff.repeat(WF,1,1), groups=WF)
    dWi = _conv1d_same(Wc_i, diff.repeat(WF,1,1), groups=WF)
    Wt  = torch.complex(dWr.squeeze(0), dWi.squeeze(0)).view(K, n_freqs, -1)
    return Wc, Wt, freqs

def sst_from_cwt_gpu(Z, sf, device=None, n_cwt_freqs=96, cycles=(2.0,6.0),
                     n_bins=N_LOG_BINS, fmin=FMIN, fmax=FMAX,
                     amp_quantile=0.50, amp_scale=0.5):
    """
    SST via reassignment of complex CWT:
    Returns: (power_bins[K, n_bins], centers[n_bins]) as numpy.
    """
    if torch is None:
        raise RuntimeError("PyTorch required for SST-from-CWT.")
    if isinstance(Z, np.ndarray):
        x = torch.from_numpy(Z.astype(np.float32))
    else:
        x = Z.to(torch.float32)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    K, T = x.shape
    Wc, Wt, freqs = cwt_complex_torch(x, sf, device=device, n_freqs=n_cwt_freqs, cycles=cycles)
    eps = 1e-12
    omega = torch.imag(Wt / (Wc + eps)) / (2*math.pi)

    edges = torch.logspace(math.log10(fmin), math.log10(fmax), n_bins+1, device=omega.device)
    centers = torch.sqrt(edges[:-1]*edges[1:])

    f_inst = torch.clamp(omega, float(fmin), float(fmax))
    idx = torch.bucketize(f_inst, edges) - 1
    idx = idx.clamp_min(0).clamp_max(n_bins-1)

    amp = torch.abs(Wc)
    med = amp.view(K, -1).quantile(amp_quantile, dim=1).view(K, 1, 1)
    mask = (amp > (med * amp_scale)).to(amp.dtype)

    src = (amp**2) * mask
    P_bins = torch.zeros((K, n_bins, T), device=omega.device, dtype=src.dtype)
    P_bins.scatter_add_(1, idx, src)

    power = P_bins.mean(dim=2)
    return power.detach().cpu().numpy(), centers.detach().cpu().numpy()

def sst_power_modes(Z, sf, device=None, n_cwt_freqs=96, cycles=(2.0,6.0)):
    return sst_from_cwt_gpu(Z, sf, device=device, n_cwt_freqs=n_cwt_freqs, cycles=cycles)

# ----------------- PATHS -----------------
def engine_root(engine: str) -> str:
    return os.path.join(FEATURES_DIR, f"{engine}_{LAPL_SUFFIX}")

def paths_for_K(engine: str, K: int):
    root = engine_root(engine)
    bases = ensure_dir(os.path.join(root, "bases"))
    npz_root = ensure_dir(os.path.join(root, "npz", f"K{K}"))
    img_root = os.path.join(root, "images_rgb", f"K{K}")
    img_incp = os.path.join(img_root, "inception")
    for d in [img_root, img_incp]: ensure_dir(d)
    man224 = os.path.join(img_root, f"manifest_224_{engine}.csv")
    man299 = os.path.join(img_incp, f"manifest_299_{engine}.csv")
    uk_path = os.path.join(bases, f"UK_{K}_{LAPL_SUFFIX}.npy")
    meta_path = os.path.join(bases, "graph_meta_norm.json")
    return dict(root=root, bases=bases, npz=npz_root, img224=img_root, img299=img_incp,
                man224=man224, man299=man299, uk=uk_path, meta=meta_path)

# -------- Manifest rebuild from image folders (for resume) --------
FN_RE = re.compile(r"(?P<subj>\d{3})_(?P<task>[^_]+)_(?P<label>[^_]+)_(?P<split>[^_]+)_win-(?P<win>\d+)\.png$")

def rebuild_manifest(images_root: str, csv_path: str,
                     exclude_subdirs: set | None = None,
                     require_substring: str | None = None,
                     forbid_substring: str | None = None):
    rows = []
    for dirpath, dirs, files in os.walk(images_root, topdown=True):
        if exclude_subdirs:
            dirs[:] = [d for d in dirs if d not in exclude_subdirs]
        for f in files:
            if not f.endswith(".png"):
                continue
            m = FN_RE.match(f)
            if not m:
                continue
            p = os.path.join(dirpath, f).replace("\\","/")
            if require_substring and require_substring not in p:
                continue
            if forbid_substring and forbid_substring in p:
                continue
            d = m.groupdict()
            rows.append({
                "subject": d["subj"],
                "window_idx": int(d["win"]),
                "split": d["split"],
                "label": d["label"],
                "task": d["task"],
                "image_path": p
            })
    rows.sort(key=lambda r: (r["subject"], r["window_idx"]))
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return len(rows)

# ----------------- MAIN -----------------
def main():
    ap = argparse.ArgumentParser("Generate multi-K (normalized Laplacian) features/images + recon error (resumable)")
    ap.add_argument("--K-list", type=str, default="6,9,12,15", help="Comma-separated K values")
    ap.add_argument("--tf-engines", type=str, default="stft,cwt,sst",
                    help="Subset of: stft,cwt,sst")
    ap.add_argument("--device", type=str, default="cuda",
                    help="cuda|cpu (STFT & CWT/SST will use CUDA if available)")
    ap.add_argument("--cwt-freqs", type=int, default=64, help="#freqs for CWT kernel bank (SST uses its own rebin to 60)")
    ap.add_argument("--cwt-cycles", type=str, default="2.0,6.0", help="lo,hi cycles (e.g., 2,6)")
    ap.add_argument("--no-images", action="store_true", help="Skip writing PNGs & manifests")
    ap.add_argument("--resume", action="store_true", help="Skip (engine,K,subject) if NPZ already exists")
    ap.add_argument("--overwrite", action="store_true", help="Ignore resume; recompute everything")
    ap.add_argument("--log-every", type=int, default=50)
    args = ap.parse_args()

    # Device
    device = None
    if torch is not None and args.device.lower() == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
        print("[INFO] Using CUDA for STFT, CWT, and SST")
    else:
        print("[INFO] Using CPU (or torch unavailable)")

    # Engines
    engines = [e.strip().lower() for e in args.tf_engines.split(",") if e.strip()]
    engines = [e for e in engines if e in {"stft","cwt","sst"}]
    if not engines:
        raise SystemExit("No valid engines selected (use --tf-engines stft,cwt,sst)")

    # CWT cycles
    cyc = args.cwt_cycles.split(",")
    if len(cyc) == 2:
        cwt_cycles = (float(cyc[0]), float(cyc[1]))
    else:
        cwt_cycles = float(cyc[0])

    # K list
    K_LIST = sorted(set(int(x) for x in args.K_list.split(",") if x.strip()))

    # Subjects
    sub_df = pd.read_csv(SPLIT_CSV)

    # Precompute bases (same for all engines)
    U_by_K = {}
    for K in K_LIST:
        U_K, evals = build_basis_normalized(CANON_19, K_NEIGHBORS, K)
        U_by_K[K] = (U_K, evals)

    # Save bases per engine
    for e in engines:
        for K in K_LIST:
            P = paths_for_K(e, K)
            ensure_dir(P["bases"])
            np.save(P["uk"], U_by_K[K][0])
            with open(P["meta"], "w") as f:
                json.dump({
                    "canon_channels": CANON_19,
                    "k_neighbors": K_NEIGHBORS,
                    "K_modes": K,
                    "laplacian_type": LAPL_SUFFIX,
                    "normalized_laplacian": True
                }, f, indent=2)

    # recon-error accumulators (per engine, collected this run)
    recon_rows_by_engine = {e: [] for e in engines}

    # Main loop
    for _, row in sub_df.iterrows():
        subj = str(row["subject"]).zfill(3)
        label = str(row["label"]) if 'label' in row else '0'
        split = str(row.get("split", "unknown"))

        # locate EEG
        task_found, eeg_path = None, ""
        if TASK:
            eeg_path = os.path.join(BIDS_ROOT, f"sub-{subj}", "eeg", f"sub-{subj}_task-{TASK}_eeg.set")
            if os.path.exists(eeg_path): task_found = TASK
        if task_found is None:
            matches = glob.glob(os.path.join(BIDS_ROOT, f"sub-{subj}", "eeg", f"sub-{subj}_task-*_eeg.set"))
            if not matches:
                print(f"[MISS] sub-{subj}: no EEG .set"); continue
            eeg_path = matches[0]
            task_found = os.path.basename(eeg_path).split("_task-")[1].split("_")[0]

        try:
            raw = mne.io.read_raw_eeglab(eeg_path, preload=True, verbose="ERROR")
            raw.set_montage("standard_1020", on_missing="warn")
            raw = reorder_to_canonical(raw)
            sf = float(raw.info["sfreq"])
            if RESAMPLE_SF is not None and not np.isclose(sf, RESAMPLE_SF, rtol=1e-3, atol=1e-3):
                raw.resample(RESAMPLE_SF, npad="auto"); sf = float(raw.info["sfreq"])
                print(f"[OK] sub-{subj} [{task_found}]: resampled to {sf:.1f} Hz")
            else:
                print(f"[OK] sub-{subj} [{task_found}]: sf={sf:.1f} Hz")
            X = raw.get_data()  # (19, T)

            approx_nw = max(0, int((X.shape[1]/sf - WIN_S) / (WIN_S*(1-OVERLAP))) + 1)
            print(f"[INFO] sub-{subj}: ~{approx_nw} windows; engines={engines}")

            t0 = time.time()
            F60m_ref_by_engine = {e: None for e in engines}

            # Process per engine per K (honor resume)
            for e in engines:
                for K in K_LIST:
                    Pth = paths_for_K(e, K)
                    out_npz = os.path.join(Pth["npz"], f"{subj}_{task_found}_{label}_ALL_tfeats.npz")
                    if args.resume and not args.overwrite and os.path.exists(out_npz):
                        # already done, skip
                        # print(f"[SKIP] {e} K={K} sub-{subj} (resume)")
                        continue

                    U_K = U_by_K[K][0]

                    mode_bp_list, mode_psd60_list, mode_rgb3_list = [], [], []
                    per_num, per_den, per_nw = 0.0, 0.0, 0

                    win_counter = 0
                    for widx, seg, start in sliding_windows(X, sf, WIN_S, OVERLAP, NAN_FRAC_SKIP):
                        Z = U_K.T @ seg  # (K, T)

                        # recon error (projection only)
                        Pmat = U_K @ U_K.T
                        recon = seg - (Pmat @ seg)
                        per_num += float((recon**2).sum())
                        per_den += float((seg**2).sum() + 1e-12)
                        per_nw  += 1

                        try:
                            if e == "stft":
                                powK, freqs_tf = stft_power_modes(Z, sf, device=device)
                                psd60, F60m = log_bin_psd(powK, freqs_tf, N_LOG_BINS, FMIN, FMAX)
                                bp5 = canonical_bandpower(powK, freqs_tf)
                            elif e == "cwt":
                                powK, freqs_tf = cwt_power_modes(Z, sf, device=device,
                                                                 n_freqs=args.cwt_freqs, cycles=cwt_cycles)
                                psd60, F60m = log_bin_psd(powK, freqs_tf, N_LOG_BINS, FMIN, FMAX)
                                bp5 = canonical_bandpower(powK, freqs_tf)
                            elif e == "sst":
                                # SST already returns 60 log bins between FMIN..FMAX
                                powK, F60m = sst_power_modes(Z, sf, device=device,
                                                                 n_cwt_freqs=max(args.cwt_freqs, 64),
                                                                 cycles=cwt_cycles)
                                if powK is None:
                                    continue # SST failed for this window
                                psd60 = powK
                                bp5 = canonical_bandpower(psd60, F60m)
                            else:
                                continue

                            rgb3 = rgb_from_bands(bp5)
                            
                            # Cache the frequency bins for saving the NPZ file later
                            if F60m_ref_by_engine[e] is None:
                                F60m_ref_by_engine[e] = F60m
                            
                            mode_psd60_list.append(psd60)
                            mode_bp_list.append(bp5)
                            mode_rgb3_list.append(rgb3)

                            if not args.no_images:
                                img224_dir = ensure_dir(os.path.join(Pth["img224"], split, label, f"sub-{subj}"))
                                img299_dir = ensure_dir(os.path.join(Pth["img299"], split, label, f"sub-{subj}"))
                                fn = f"{subj}_{task_found}_{label}_{split}_win-{widx:04d}.png"
                                p224 = os.path.join(img224_dir, fn)
                                p299 = os.path.join(img299_dir, fn)
                                # Skip writing if exists (resume-friendly), else write
                                if not os.path.exists(p224):
                                    img224 = make_band_rgb_image(rgb3, PRE_RESIZE_WIDTH, 224)
                                    img224.save(p224)
                                if not os.path.exists(p299):
                                    img299 = make_band_rgb_image(rgb3, PRE_RESIZE_WIDTH, 299)
                                    img299.save(p299)

                        except Exception as ex:
                            print(f"[WARN] sub-{subj} win-{widx} engine={e} K={K} skipped: {ex}")

                        win_counter += 1
                        if args.log_every and (win_counter % args.log_every == 0):
                            print(f"[PROGRESS] {e} K={K} sub-{subj}: win {win_counter} (~{time.time()-t0:.1f}s)")

                    # Save NPZ (this is our unit of 'done' for resume)
                    if per_nw > 0 and mode_bp_list:
                        mode_bandpower = np.stack(mode_bp_list, axis=0)      # (wins, K, 5)
                        mode_psd60     = np.stack(mode_psd60_list, axis=0)  # (wins, K, 60)
                        mode_rgb3      = np.stack(mode_rgb3_list, axis=0)    # (wins, K, 3)
                        meta = {
                            "subject": subj, "label": label, "task": task_found,
                            "sfreq": sf, "win_s": WIN_S, "overlap": OVERLAP, "nan_frac_skip": NAN_FRAC_SKIP,
                            "fmin": FMIN, "fmax": FMAX, "n_log_bins": N_LOG_BINS, "band_order": BAND_ORDER,
                            "K_modes": K, "k_neighbors": K_NEIGHBORS, "laplacian_type": LAPL_SUFFIX,
                            "normalized_laplacian": True,
                            "n_windows": int(mode_bandpower.shape[0]), "n_channels": len(CANON_19),
                            "engine": e
                        }
                        np.savez_compressed(out_npz,
                            mode_bandpower=mode_bandpower, mode_psd60=mode_psd60, mode_rgb3=mode_rgb3,
                            F60=F60m_ref_by_engine[e], freqs=F60m_ref_by_engine[e], meta=json.dumps(meta))
                        print(f"[SAVE] {e.upper()} K={K} sub-{subj} -> wins={meta['n_windows']} -> {out_npz}")

                        recon_rows_by_engine[e].append({
                            "engine": e, "K": K, "subject": subj,
                            "num": per_num, "den": per_den,
                            "n_windows": per_nw,
                            "recon_error": per_num / max(per_den, 1e-12)
                        })
                    else:
                        print(f"[SKIP] {e.upper()} K={K} sub-{subj}: no valid windows")

            print(f"[DONE] sub-{subj} in {time.time()-t0:.1f}s")

        except Exception as ex:
            print(f"[ERR] sub-{subj} [{task_found}]: {ex}")

    # Rebuild manifests from files on disk (resume-friendly)
    if not args.no_images:
        for e in engines:
            for K in K_LIST:
                P = paths_for_K(e, K)
                n224 = rebuild_manifest(P["img224"], P["man224"],
                                        exclude_subdirs={"inception"},
                                        forbid_substring="/inception/")
                n299 = rebuild_manifest(P["img299"], P["man299"],
                                        require_substring="/inception/")
                print(f"[IMAGES] {e} K={K}: {n224} (224) | {n299} (299) -> manifests written")

    # Merge recon CSVs with any existing (so resume produces cumulative files)
    for e in engines:
        root = engine_root(e)
        by_subj_path = os.path.join(root, f"recon_error_{e}_{LAPL_SUFFIX}_by_subject.csv")
        new_df = pd.DataFrame(recon_rows_by_engine[e])
        if os.path.exists(by_subj_path):
            old_df = pd.read_csv(by_subj_path)
            # drop duplicates of (subject,K)
            if not new_df.empty:
                keycols = ["subject","K"]
                merged = pd.concat([old_df, new_df]).drop_duplicates(subset=keycols, keep="last")
            else:
                merged = old_df
        else:
            merged = new_df
        merged.to_csv(by_subj_path, index=False)
        print(f"[RECON] by-subject written: {by_subj_path}")

        # overall
        if not merged.empty:
            rows = []
            for K in sorted(merged["K"].unique()):
                g = merged[merged["K"] == K]
                rows.append({
                    "engine": e,
                    "K": int(K),
                    "recon_error_mean": float((g["num"].sum()) / max(g["den"].sum(), 1e-12)),
                    "recon_error_std": float(g["recon_error"].std(ddof=0)) if len(g)>1 else 0.0,
                    "n_subjects": int(g["subject"].nunique()),
                    "total_windows": int(g["n_windows"].sum())
                })
            df_overall = pd.DataFrame(rows).sort_values("K")
        else:
            df_overall = pd.DataFrame(columns=["engine","K","recon_error_mean","recon_error_std","n_subjects","total_windows"])
        overall_path = os.path.join(root, f"recon_error_{e}_{LAPL_SUFFIX}_overall.csv")
        df_overall.to_csv(overall_path, index=False)
        print(f"[RECON] overall {e}:\n{df_overall.to_string(index=False)}")
        print(f"[OK] wrote {overall_path}")

if __name__ == "__main__":
    mne.set_log_level("WARNING")
    main()