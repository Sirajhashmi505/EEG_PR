# comb_engine.py
# -------------------------------------------------------------------------
# Generate EEG graph-harmonic features + RGB images for K in {6,9,12,15}
# with TF engines {stft, cwt (Morlet), sst}. Uses a COMBINATORIAL Laplacian
# (kNN + heat-kernel weights) on the 10-20 scalp geometry.
#
# New:
# - CWT on GPU via grouped 1D conv (complex Morlet bank)
# - SST on GPU built from the GPU CWT: --sst-impl gpu_from_cwt (default)
# - CPU/ssqueezepy SST fallback:     --sst-impl ssqueezepy
# - Bulletproof manifests: 224 vs inception/299 never mixed
# - Robust guards (no "need at least one array to stack")
# -------------------------------------------------------------------------

import os, glob, json, time, argparse
import numpy as np
import pandas as pd

import mne
from PIL import Image
from scipy.spatial.distance import cdist

import torch
import torch.nn.functional as F

# Optional/reference SST backend
try:
    from ssqueezepy import ssq_cwt as _ssq_cwt
    from ssqueezepy import Wavelet as _Wavelet
    _HAS_SSQ = True
except Exception:
    _HAS_SSQ = False

# ----------------- USER DEFAULTS -----------------
BIDS_ROOT     = "/home/user/siraj/Project (2)-001/Project/data/ds004504/derivatives"
SPLIT_CSV     = "/home/user/siraj/Project (2)-001/Project/splits/subject_split.csv"
FEATURES_DIR  = "/home/user/siraj/Project (2)-001/Project/features"
TASK          = "eyesclosed"

# Windowing / TF
RESAMPLE_SF   = 250.0
WIN_S         = 8.0
OVERLAP       = 0.75
NAN_FRAC_SKIP = 0.20

# Frequency range & binning
FMIN, FMAX    = 1.0, 45.0
N_LOG_BINS    = 60

# Graph (COMBINATORIAL laplacian + heat-kernel weights on a kNN graph)
K_NEIGHBORS = 6
LAPL_SUFFIX = "comb"      # naming

# Canonical montage
CANON_19 = ["Fp1","Fp2","F7","F3","Fz","F4","F8",
            "T7","C3","Cz","C4","T8","P7","P3","Pz","P4","P8","O1","O2"]
RENAME_MAP = {"T3":"T7","T4":"T8","T5":"P7","T6":"P8"}

# Images
PRE_RESIZE_WIDTH = 64
SAVE_TORCH_PT = False

# Bands & RGB craft
BANDS = {"delta": (1,4), "theta": (4,8), "alpha": (8,13), "beta": (13,30), "gamma": (30,45)}
BAND_ORDER = ["delta","theta","alpha","beta","gamma"]
RGB_SOFTMAX_TAU = 0.5
RGB_BRIGHT_PCT = (10,90)
RGB_BRIGHT_RANGE = (0.4,1.0)
RGB_USE_LOG_POWER = True
RGB_USE_RELATIVE_POWER = True

# ---- SST fixed grid (for robust interpolation) ----
SST_GRID_N = 180
SST_FREF = np.linspace(FMIN, FMAX, SST_GRID_N).astype(np.float32)

# ----------------- UTILS -----------------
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

def standard1020_positions(names):
    montage = mne.channels.make_standard_montage('standard_1020')
    pos = montage.get_positions()['ch_pos']
    missing = [ch for ch in names if ch not in pos]
    if missing: raise RuntimeError(f"Missing 10-20 positions for: {missing}")
    return np.array([pos[ch] for ch in names], float)

def build_basis_combinatorial(canon_names, k_neighbors, K):
    Ppos = standard1020_positions(canon_names)
    D = cdist(Ppos, Ppos)
    sigma = np.median(D[D > 0])
    A_heat = np.exp(-(D**2)/(2*sigma**2)); np.fill_diagonal(A_heat, 0.0)

    N = A_heat.shape[0]
    keep = np.zeros_like(A_heat, dtype=bool)
    for i in range(N):
        idx = np.argsort(D[i])[1:k_neighbors+1]
        keep[i, idx] = True
    keep = np.logical_or(keep, keep.T)
    A = A_heat * keep

    d = A.sum(axis=1)
    L = np.diag(d) - A

    evals, U = np.linalg.eigh(L)
    order = np.argsort(evals)
    U = U[:, order]
    if K >= U.shape[1]:
        raise ValueError(f"K={K} exceeds available modes.")
    U_K = U[:, 1:K+1]  # skip DC
    return U_K, evals[order]

def reorder_to_canonical(raw):
    apply_map = {k:v for k,v in RENAME_MAP.items() if k in raw.ch_names}
    if apply_map: raw.rename_channels(apply_map)
    raw.pick_types(eeg=True)
    present = [ch for ch in CANON_19 if ch in raw.ch_names]
    missing = [ch for ch in CANON_19 if ch not in raw.ch_names]
    if missing: raise RuntimeError(f"Missing required EEG channels: {missing}")
    raw.reorder_channels(present)
    return raw

# ----------------- Torch helpers -----------------
def canonical_bandpower_torch(psd: torch.Tensor, freqs, order=BAND_ORDER) -> torch.Tensor:
    """
    psd:    (n_sig, n_freqs)  -> e.g., (K, F) or (K, 60) for SST-binned
    freqs:  (n_freqs,) numpy or torch (Hz)
    returns (n_sig, 5) in BAND_ORDER
    """
    if isinstance(freqs, np.ndarray):
        f = torch.from_numpy(freqs).to(psd.device, dtype=psd.dtype)
    else:
        f = freqs.to(psd.device, dtype=psd.dtype)

    feats = []
    for name in order:
        lo, hi = BANDS[name]
        m = (f >= lo) & (f < hi)
        feats.append(psd[:, m].mean(dim=1) if m.any()
                     else torch.zeros(psd.shape[0], device=psd.device, dtype=psd.dtype))
    out = torch.stack(feats, dim=1)  # (n_sig, 5)
    return out

def _robust_scale_1d_torch(v: torch.Tensor,
                            pct=(10,90), out_range=(0.4, 1.0)) -> torch.Tensor:
    lo = torch.quantile(v, pct[0]/100.0)
    hi = torch.quantile(v, pct[1]/100.0)
    denom = (hi - lo).clamp_min(1e-12)
    t = ((v - lo) / denom).clamp(0,1)
    return out_range[0] + t*(out_range[1]-out_range[0])

def rgb_from_bands_torch(bandpower_5: torch.Tensor) -> torch.Tensor:
    """
    bandpower_5: (K, 5) -> rgb: (K, 3) in [0,1]
    """
    eps = 1e-12
    X = bandpower_5
    total = X.sum(dim=1) + eps
    if RGB_USE_LOG_POWER:
        X = torch.log10(X + eps)
        X = X - X.min(dim=1, keepdim=True).values
    if RGB_USE_RELATIVE_POWER:
        X = X / (X.sum(dim=1, keepdim=True) + eps)

    r = X[:, 0] + X[:, 1]
    g = X[:, 2]
    b = X[:, 3] + X[:, 4]
    C = torch.stack([r, g, b], dim=1)           # (K,3)
    P = torch.softmax(C / max(RGB_SOFTMAX_TAU, 1e-6), dim=1)

    bright = _robust_scale_1d_torch(total, pct=RGB_BRIGHT_PCT, out_range=RGB_BRIGHT_RANGE)
    rgb = P * bright.unsqueeze(1)
    return rgb.clamp_(0, 1)

def log_bin_psd_torch(psd: torch.Tensor, freqs, n_bins, fmin, fmax):
    """
    psd:    (K, F) torch
    freqs: numpy or torch length F
    returns: (K, n_bins) torch, and numpy centers (n_bins,)
    """
    if isinstance(freqs, torch.Tensor):
        f = freqs.to(psd.device, dtype=psd.dtype)
    else:
        f = torch.from_numpy(freqs).to(psd.device, dtype=psd.dtype)

    edges = torch.logspace(np.log10(fmin), np.log10(fmax), n_bins + 1, device=psd.device, dtype=psd.dtype)
    centers = torch.sqrt(edges[:-1]*edges[1:])
    out_cols = []
    for b in range(n_bins):
        m = (f >= edges[b]) & (f < edges[b+1])
        out_cols.append(psd[:, m].mean(dim=1) if m.any()
                          else torch.zeros(psd.shape[0], device=psd.device, dtype=psd.dtype))
    out = torch.stack(out_cols, dim=1)  # (K, n_bins)
    return out, centers.detach().cpu().numpy()

def make_band_rgb_image_torch(rgb_modes: torch.Tensor, pre_width: int, final_size: int) -> Image.Image:
    """
    rgb_modes: (K,3) torch in [0..1]
    """
    x = rgb_modes.detach().clamp(0,1).cpu().numpy()  # (K,3)
    arr = np.repeat(x[:, None, :], repeats=max(1, pre_width), axis=1)  # (K,W,3)
    u8 = (arr * 255.0).astype(np.uint8)
    img = Image.fromarray(u8).resize((final_size, final_size), resample=Image.BICUBIC)
    return img

# ----------------- TF engines: STFT (torch), CWT (torch) -----------------
def stft_psd_torch(Z: torch.Tensor, sf: float, device, n_fft=512, hop_frac=0.25):
    """
    Z: (K, T) torch (device)
    returns: psd (K, F_in_range), freqs (F_in_range,)
    """
    K, T = Z.shape
    win = torch.hann_window(n_fft, device=Z.device, dtype=Z.dtype)
    hop = max(1, int(n_fft*hop_frac))
    S = torch.stft(Z, n_fft=n_fft, hop_length=hop, window=win, return_complex=True, center=True, pad_mode='reflect')
    P = (S.real**2 + S.imag**2).mean(dim=2)  # (K, F) average over time frames
    Fbins = S.shape[1]
    freqs = torch.linspace(0, sf/2, Fbins, device=Z.device, dtype=Z.dtype)
    m = (freqs >= FMIN) & (freqs <= FMAX)
    return P[:, m], freqs[m]

# ---- CWT complex bank (GPU) ----
_CWT_BANK = {}

def _cycles_key(cycles):
    if isinstance(cycles, (list, tuple)): return (float(cycles[0]), float(cycles[1]))
    return float(cycles)

def _morlet_kernel_time(f_hz, sf, cycles, T):
    if isinstance(cycles, (tuple, list)):
        c_lo, c_hi = float(cycles[0]), float(cycles[1])
        alpha = (f_hz - FMIN) / max(FMAX - FMIN, 1e-6)
        n_cyc = c_lo*(1.0 - alpha) + c_hi*alpha
    else:
        n_cyc = float(cycles)
    sigma_t = n_cyc / (2*np.pi*f_hz)
    half_w = int(np.ceil(4*sigma_t*sf))
    L = min(2*half_w+1, T if T % 2 == 1 else T-1)
    L = max(L, 3)
    t = torch.linspace(-(L//2), (L//2), L, dtype=torch.float32) / sf
    carrier = torch.exp(2j*np.pi*torch.as_tensor(f_hz, dtype=torch.float32)*t)
    gauss = torch.exp(-0.5*(t/(sigma_t+1e-12))**2)
    w = carrier * gauss
    w = w / torch.sqrt((w.real**2 + w.imag**2).sum())
    return w

def _get_cwt_bank(T:int, sf:float, n_freqs:int, cycles):
    key = (int(T), float(sf), int(n_freqs), _cycles_key(cycles))
    if key in _CWT_BANK:
        return _CWT_BANK[key]
    freqs = torch.logspace(np.log10(FMIN), np.log10(FMAX), n_freqs, dtype=torch.float32)
    kernels = [_morlet_kernel_time(float(fi), sf, cycles, T) for fi in freqs.tolist()]
    Lmax = max(w.numel() for w in kernels)
    Wr, Wi = [], []
    for w in kernels:
        padL = (Lmax - w.numel()) // 2
        padR = Lmax - w.numel() - padL
        wr = F.pad(w.real, (padL, padR))
        wi = F.pad(w.imag, (padL, padR))
        Wr.append(wr); Wi.append(wi)
    Wr = torch.stack(Wr, dim=0)
    Wi = torch.stack(Wi, dim=0)
    _CWT_BANK[key] = (freqs, Wr, Wi, Lmax)
    return _CWT_BANK[key]

def cwt_power_torch(Z: torch.Tensor, sf: float, device, n_freqs=96, cycles=(2.0, 6.0)):
    K, T = Z.shape
    freqs, Wr, Wi, Lmax = _get_cwt_bank(T, sf, n_freqs, cycles)
    freqs = freqs.to(device); Wr = Wr.to(device); Wi = Wi.to(device)
    x = Z.to(device).unsqueeze(0)
    Wr_g = Wr.unsqueeze(1).repeat(K, 1, 1).reshape(K*len(freqs), 1, Lmax)
    Wi_g = Wi.unsqueeze(1).repeat(K, 1, 1).reshape(K*len(freqs), 1, Lmax)
    y_r = F.conv1d(x, Wr_g, padding='same', groups=K)
    y_i = F.conv1d(x, Wi_g, padding='same', groups=K)
    power = (y_r**2 + y_i**2).mean(dim=2).view(K, -1)
    return power, freqs

def cwt_complex_torch(Z: torch.Tensor, sf: float, device, n_freqs=96, cycles=(2.0, 6.0)):
    K, T = Z.shape
    freqs, Wr, Wi, Lmax = _get_cwt_bank(T, sf, n_freqs, cycles)
    freqs = freqs.to(device); Wr = Wr.to(device); Wi = Wi.to(device)
    x = Z.to(device).unsqueeze(0)
    Wr_g = Wr.unsqueeze(1).repeat(K, 1, 1).reshape(K*len(freqs), 1, Lmax)
    Wi_g = Wi.unsqueeze(1).repeat(K, 1, 1).reshape(K*len(freqs), 1, Lmax)
    y_r = F.conv1d(x, Wr_g, padding='same', groups=K).view(1, K, -1, T)
    y_i = F.conv1d(x, Wi_g, padding='same', groups=K).view(1, K, -1, T)
    Wc = torch.complex(y_r.squeeze(0), y_i.squeeze(0))
    return Wc, freqs

# ----------------- SST -----------------
def sst_from_cwt_gpu(Z: torch.Tensor, sf: float, device, n_freqs=96, cycles=(2.0,6.0),
                     n_bins=60, fmin=FMIN, fmax=FMAX, amp_thresh_rel=1e-3):
    """
    Build SST from GPU CWT.
    Returns:
      P_bins (K, n_bins) torch, centers (n_bins,) numpy
    """
    Wc, freqs = cwt_complex_torch(Z, sf, device, n_freqs=n_freqs, cycles=cycles)  # (K,F,T)
    if Wc is None:
        return None, None
    dt = 1.0 / float(sf)

    # finite-difference derivative along time
    Wc_fwd = torch.cat([Wc[..., 1:], Wc[..., -1:]], dim=-1)
    Wc_back= torch.cat([Wc[..., :1], Wc[..., :-1]], dim=-1)
    Wt = (Wc_fwd - Wc_back) / (2*dt)

    ratio = Wt / (Wc + 1e-12)
    f_inst = (ratio.imag / (2*np.pi)).clamp(fmin - 10.0, fmax + 10.0)

    amp2 = (Wc.real**2 + Wc.imag**2)
    # per-mode robust threshold
    med = amp2.view(amp2.shape[0], -1).median(dim=1).values.clamp_min(1e-12).view(-1,1,1)
    mask = (amp2 >= amp_thresh_rel * med)

    # log-bin mapping (vectorized)
    log_fmin = np.log10(max(fmin, 1e-6)); log_fmax = np.log10(max(fmax, 1.0))
    if np.isclose(log_fmax, log_fmin):
        return None, None
    lf = torch.log10(f_inst.clamp(min=10**log_fmin, max=10**log_fmax))
    idx = torch.floor((lf - log_fmin) / (log_fmax - log_fmin) * n_bins).to(torch.long)
    idx = idx.clamp(0, n_bins-1)

    K, Fq, T = amp2.shape
    P_bins = torch.zeros((K, n_bins, T), device=device, dtype=amp2.dtype)
    src = amp2 * mask
    P_bins.scatter_add_(dim=1, index=idx, src=src)
    P_bins = P_bins.mean(dim=2)

    # centers
    edges = np.logspace(np.log10(fmin), np.log10(fmax), n_bins + 1)
    centers = np.sqrt(edges[:-1]*edges[1:])
    return P_bins, centers

def sst_psd_ssqueezepy(Z: torch.Tensor, sf: float, nv: int = 16):
    """Reference CPU SST via ssqueezepy (if available). Returns torch tensors on CPU."""
    if not _HAS_SSQ:
        return None, None
    Z_cpu = Z.detach().cpu().numpy()
    K, _ = Z_cpu.shape
    w = _Wavelet(('morlet', {'mu': 5}))
    powers = []
    f_ref = None
    
    # warmup to get freq grid
    for k in range(K):
        try:
            Tx, fs, *_ = _ssq_cwt(Z_cpu[k], wavelet=w, fs=sf, nv=nv)
            m = (fs >= FMIN) & (fs <= FMAX)
            if np.any(m):
                f_ref = fs[m].astype(np.float32)
                break
        except Exception:
            continue
    if f_ref is None:
        print("[WARN] SST (ssqueezepy) could not establish a frequency grid; skipping.")
        return None, None

    for k in range(K):
        try:
            Tx, fs, *_ = _ssq_cwt(Z_cpu[k], wavelet=w, fs=sf, nv=nv)
            Pk = (np.abs(Tx)**2).mean(axis=1).astype(np.float32)
            m = (fs >= FMIN) & (fs <= FMAX)
            fs_use = fs[m].astype(np.float32)
            Pk_use = Pk[m].astype(np.float32)
            if fs_use.size > 0:
                Pk_interp = np.interp(f_ref, fs_use, Pk_use, left=0.0, right=0.0).astype(np.float32)
            else:
                Pk_interp = np.zeros_like(f_ref, dtype=np.float32)
            powers.append(Pk_interp)
        except Exception as e:
            powers.append(np.zeros_like(f_ref, dtype=np.float32))
            print(f"[WARN] ssqueezepy SST mode {k} failed: {e}; zeros used.")
    
    # Check if any valid power was collected
    if not any(np.sum(p) > 0 for p in powers):
        return None, None
        
    P = torch.from_numpy(np.stack(powers, axis=0))
    freqs_t = torch.from_numpy(f_ref)
    return P, freqs_t

# ----------------- Path helpers -----------------
def engine_paths(engine:str, K:int):
    base = os.path.join(FEATURES_DIR, engine)
    bases_dir = ensure_dir(os.path.join(base, "bases"))
    images_base = ensure_dir(os.path.join(base, "images_rgb", f"K{K}"))
    images_224 = images_base
    images_299 = ensure_dir(os.path.join(images_base, "inception"))
    npz_dir = ensure_dir(os.path.join(base, "npz", f"K{K}"))
    man224 = os.path.join(images_224, f"manifest_224_{engine}.csv")
    man299 = os.path.join(images_299, f"manifest_299_{engine}.csv")
    uk_path = os.path.join(bases_dir, f"UK_{K}_{LAPL_SUFFIX}.npy")
    meta_path = os.path.join(bases_dir, f"graph_meta_{LAPL_SUFFIX}.json")
    return dict(base=base, bases=bases_dir, images_224=images_224, images_299=images_299,
                npz_dir=npz_dir, man224=man224, man299=man299, uk_path=uk_path, meta_path=meta_path)

# ----------------- MAIN -----------------
def main():
    ap = argparse.ArgumentParser("Generate multi-K (combinatorial) TF features/images + recon error")
    ap.add_argument("--K-list", type=str, default="6,9,12,15", help="Comma-separated K values")
    ap.add_argument("--tf-engines", type=str, default="stft,cwt,sst",
                    help="Subset of stft,cwt,sst (sst requires ssqueezepy)")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                    choices=["cuda","cpu"])
    ap.add_argument("--no-images", action="store_true", help="Skip writing PNGs (faster)")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--cwt-freqs", type=int, default=96)
    ap.add_argument("--cwt-cycles", type=str, default="2.0,6.0", help="lo,hi cycles for Morlet")
    ap.add_argument("--sst-impl", type=str, default="gpu_from_cwt",
                    choices=["gpu_from_cwt","ssqueezepy"], help="SST implementation")
    ap.add_argument("--sst-amp-thresh", type=float, default=1e-3,
                    help="Relative amplitude threshold vs per-mode median for SST reassignment")
    ap.add_argument("--sst-nv", type=int, default=16, help="Voices/octave for ssqueezepy SST")
    args = ap.parse_args()

    engines = [e.strip().lower() for e in args.tf_engines.split(",") if e.strip()]
    engines = [e for e in engines if e in ("stft","cwt","sst")]
    if not engines:
        print("[WARN] No valid engines selected; defaulting to STFT.")
        engines = ["stft"]

    K_LIST = sorted({int(x) for x in args.K_list.split(",") if x.strip()})
    device = torch.device(args.device)
    print(f"[INFO] device={device}, engines={engines}, K={K_LIST}")
    if "sst" in engines and args.sst_impl == "gpu_from_cwt" and device.type != "cuda":
        print("[INFO] SST gpu_from_cwt will still run on CPU with torch, but CUDA is recommended.")

    cyc = args.cwt_cycles.split(",")
    if len(cyc) == 2:
        cwt_cycles = (float(cyc[0]), float(cyc[1]))
    else:
        cwt_cycles = float(cyc[0])

    ensure_dir(FEATURES_DIR)
    sub_df = pd.read_csv(SPLIT_CSV)

    # Precompute graph bases once per K, save under each engine
    U_by_K = {}
    paths_by_engineK = {}
    for K in K_LIST:
        U_K, evals = build_basis_combinatorial(CANON_19, K_NEIGHBORS, K)
        U_by_K[K] = U_K
        for engine in engines:
            P = engine_paths(engine, K)
            paths_by_engineK[(engine, K)] = P
            np.save(P["uk_path"], U_K)
            with open(P["meta_path"], "w") as f:
                json.dump({
                    "canon_channels": CANON_19,
                    "k_neighbors": K_NEIGHBORS,
                    "laplacian_type": LAPL_SUFFIX,
                    "normalized_laplacian": False
                }, f, indent=2)

    man224, man299 = {}, {}
    recon_by_subj = {}
    for engine in engines:
        man224[engine] = {K: [] for K in K_LIST}
        man299[engine] = {K: [] for K in K_LIST}
        recon_by_subj[engine] = []

    for _, row in sub_df.iterrows():
        subj_str = str(row["subject"]).zfill(3)
        label = str(row.get("label", "0"))
        split = str(row.get("split", "unknown"))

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

            data = raw.get_data()
            approx_wins = int(max(0, (data.shape[1] - int(WIN_S*sf)) // max(1,int(WIN_S*sf*(1-OVERLAP))) + 1))
            print(f"[INFO] sub-{subj_str}: ~{approx_wins} windows; engines={engines}")

            perEK_num = {e: {K: 0.0 for K in K_LIST} for e in engines}
            perEK_den = {e: {K: 0.0 for K in K_LIST} for e in engines}
            perEK_nw  = {e: {K: 0  for K in K_LIST} for e in engines}

            perEK_bp    = {e: {K: [] for K in K_LIST} for e in engines}
            perEK_psd60 = {e: {K: [] for K in K_LIST} for e in engines}
            perEK_rgb3 = {e: {K: [] for K in K_LIST} for e in engines}

            F60_ref_by_engine = {e: None for e in engines}
            freqs_ref_by_engine = {e: None for e in engines}

            win_counter = 0
            t0 = time.time()
            for win_idx, seg_np, start in sliding_windows(data, sf, WIN_S, OVERLAP, NAN_FRAC_SKIP):
                seg = torch.from_numpy(seg_np).to(device=device, dtype=torch.float32)

                for K in K_LIST:
                    U_K = torch.from_numpy(U_by_K[K]).to(device=device, dtype=torch.float32)
                    Z = (U_K.T @ seg)  # (K,T)

                    Pmat = U_K @ U_K.T
                    recon = seg - Pmat @ seg
                    num = float((recon**2).sum().detach().cpu())
                    den = float((seg**2).sum().detach().cpu() + 1e-12)

                    for engine in engines:
                        perEK_num[engine][K] += num
                        perEK_den[engine][K] += den
                        perEK_nw[engine][K]  += 1

                        try:
                            psd_f, freqs, psd60, F60, bp5 = None, None, None, None, None
                            
                            if engine == "stft":
                                psd_f, freqs = stft_psd_torch(Z, sf, device)
                                psd60, F60 = log_bin_psd_torch(psd_f, freqs, N_LOG_BINS, FMIN, FMAX)
                                bp5 = canonical_bandpower_torch(psd_f, freqs)

                            elif engine == "cwt":
                                psd_f, freqs = cwt_power_torch(Z, sf, device, n_freqs=args.cwt_freqs, cycles=cwt_cycles)
                                psd60, F60 = log_bin_psd_torch(psd_f, freqs, N_LOG_BINS, FMIN, FMAX)
                                bp5 = canonical_bandpower_torch(psd_f, freqs)

                            elif engine == "sst":
                                if args.sst_impl == "gpu_from_cwt":
                                    psd60_f, F60 = sst_from_cwt_gpu(
                                        Z, sf, device,
                                        n_freqs=args.cwt_freqs, cycles=cwt_cycles,
                                        n_bins=N_LOG_BINS, fmin=FMIN, fmax=FMAX,
                                        amp_thresh_rel=args.sst_amp_thresh
                                    )
                                    if psd60_f is None:
                                        continue
                                    psd_f = psd60_f # use the binned spectrum for other calcs
                                    freqs = torch.from_numpy(F60).to(psd60_f.device, dtype=psd60_f.dtype)
                                    psd60 = psd60_f
                                    bp5 = canonical_bandpower_torch(psd_f, freqs)
                                else: # ssqueezepy fallback
                                    psd_f, freqs = sst_psd_ssqueezepy(Z, sf, nv=args.sst_nv)
                                    if psd_f is None:
                                        continue
                                    psd_f = psd_f.to(device)
                                    freqs = freqs.to(device)
                                    psd60, F60 = log_bin_psd_torch(psd_f, freqs, N_LOG_BINS, FMIN, FMAX)
                                    bp5 = canonical_bandpower_torch(psd_f, freqs)

                            else:
                                continue

                            # Store frequency refs (first time only)
                            if F60_ref_by_engine[engine] is None:
                                F60_ref_by_engine[engine] = F60
                            if freqs_ref_by_engine[engine] is None and freqs is not None:
                                freqs_ref_by_engine[engine] = freqs.detach().cpu().numpy()
                            
                            rgb3 = rgb_from_bands_torch(bp5)

                            perEK_psd60[engine][K].append(psd60.detach().cpu().numpy())
                            perEK_bp[engine][K].append(bp5.detach().cpu().numpy())
                            perEK_rgb3[engine][K].append(rgb3.detach().cpu().numpy())

                            if not args.no_images:
                                Pk = paths_by_engineK[(engine, K)]
                                img224_dir = ensure_dir(os.path.join(Pk["images_224"], split, label, f"sub-{subj_str}"))
                                img299_dir = ensure_dir(os.path.join(Pk["images_299"], split, label, f"sub-{subj_str}"))
                                fn = f"{subj_str}_{task_found}_{label}_{split}_win-{win_counter:04d}.png"
                                img224 = make_band_rgb_image_torch(rgb3, PRE_RESIZE_WIDTH, 224)
                                p224 = os.path.join(img224_dir, fn); img224.save(p224)
                                img299 = make_band_rgb_image_torch(rgb3, PRE_RESIZE_WIDTH, 299)
                                p299 = os.path.join(img299_dir, fn); img299.save(p299)
                                
                                if SAVE_TORCH_PT:
                                    t224 = torch.from_numpy(np.array(img224)).permute(2,0,1).float()/255.0
                                    torch.save({"image": t224, "subject": subj_str, "window_idx": int(win_counter),
                                                "split": split, "label": label, "task": task_found},
                                                p224.replace(".png", ".pt"))

                                man224[engine][K].append({"subject": subj_str, "window_idx": int(win_counter),
                                                         "split": split, "label": label, "task": task_found,
                                                         "image_path": p224.replace("\\","/")})
                                man299[engine][K].append({"subject": subj_str, "window_idx": int(win_counter),
                                                         "split": split, "label": label, "task": task_found,
                                                         "image_path": p299.replace("\\","/")})
                        except Exception as e:
                            print(f"[WARN] Failed {engine} for K={K} at win={win_counter}: {e}")

                win_counter += 1
                if args.log_every and (win_counter % args.log_every == 0):
                    print(f"[PROGRESS] sub-{subj_str}: win {win_counter} (~{time.time()-t0:.1f}s elapsed)")

            # ------ save per-engine/K for this subject ------
            for engine in engines:
                for K in K_LIST:
                    if not perEK_bp[engine][K]:
                        print(f"[WARN] {engine} K={K} sub-{subj_str}: no valid windows -> skip saving.")
                        continue

                    Pk = paths_by_engineK[(engine, K)]
                    mode_bandpower = np.stack(perEK_bp[engine][K], axis=0)
                    mode_psd60     = np.stack(perEK_psd60[engine][K], axis=0)
                    mode_rgb3      = np.stack(perEK_rgb3[engine][K], axis=0)

                    out_npz = os.path.join(Pk["npz_dir"], f"{subj_str}_{task_found}_{label}_ALL_tfeats.npz")
                    meta = {
                        "subject": subj_str, "label": label, "task": task_found,
                        "sfreq": sf, "win_s": WIN_S, "overlap": OVERLAP, "nan_frac_skip": NAN_FRAC_SKIP,
                        "fmin": FMIN, "fmax": FMAX, "n_log_bins": N_LOG_BINS, "band_order": BAND_ORDER,
                        "K_modes": K, "k_neighbors": K_NEIGHBORS, "laplacian_type": LAPL_SUFFIX,
                        "n_windows": int(mode_bandpower.shape[0]), "n_channels": len(CANON_19),
                        "engine": engine
                    }
                    F60_ref = F60_ref_by_engine[engine]
                    freqs_ref = freqs_ref_by_engine[engine]
                    np.savez_compressed(out_npz,
                        mode_bandpower=mode_bandpower, mode_psd60=mode_psd60, mode_rgb3=mode_rgb3,
                        F60=np.array(F60_ref) if F60_ref is not None else None,
                        freqs=np.array(freqs_ref) if freqs_ref is not None else None,
                        meta=json.dumps(meta))
                    print(f"[SAVE] eng={engine} K={K} sub-{subj_str} [{task_found}] -> wins={meta['n_windows']} -> {out_npz}")

                    if perEK_nw[engine][K] > 0:
                        recon_by_subj[engine].append({
                            "engine": engine, "K": K, "subject": subj_str,
                            "num": perEK_num[engine][K], "den": perEK_den[engine][K],
                            "n_windows": perEK_nw[engine][K],
                            "recon_error": perEK_num[engine][K] / max(perEK_den[engine][K], 1e-12)
                        })

            print(f"[DONE] sub-{subj_str} in {time.time()-t0:.1f}s")

        except Exception as e:
            print(f"[ERR] sub-{subj_str} [{task_found}]: {e}")

    # ------------ Write manifests (hard separation/filters) ------------
    for engine in engines:
        for K in K_LIST:
            Pk = paths_by_engineK[(engine, K)]
            if man224[engine][K]:
                df224 = pd.DataFrame(man224[engine][K])
                if "image_path" in df224.columns:
                    df224 = df224[~df224["image_path"].str.contains("/inception/", regex=False)]
                df224.to_csv(Pk["man224"], index=False)
                print(f"[IMAGES] {engine} K={K}: {Pk['man224']}")
            if man299[engine][K]:
                df299 = pd.DataFrame(man299[engine][K])
                if "image_path" in df299.columns:
                    df299 = df299[df299["image_path"].str.contains("/inception/", regex=False)]
                df299.to_csv(Pk["man299"], index=False)
                print(f"[IMAGES] {engine} K={K}: {Pk['man299']}")

        df_subj = pd.DataFrame(recon_by_subj[engine])
        out_by = os.path.join(os.path.join(FEATURES_DIR, engine), f"recon_error_by_subject_{engine}.csv")
        if not df_subj.empty:
            df_subj.to_csv(out_by, index=False)
            print(f"[RECON] wrote {out_by}")

        rows = []
        for K in K_LIST:
            if not df_subj.empty:
                g = df_subj[df_subj["K"] == K]
                if not g.empty:
                    std = float(g["recon_error"].std(ddof=0)) if len(g) > 1 else 0.0
                    n_subj = int(g["subject"].nunique())
                    total_w = int(g["n_windows"].sum())
                    mean_err = float((g["num"].sum()) / max(g["den"].sum(), 1e-12))
                else:
                    std = 0.0; n_subj = 0; total_w = 0; mean_err = 0.0
            else:
                std = 0.0; n_subj = 0; total_w = 0; mean_err = 0.0

            rows.append({
                "engine": engine,
                "K": K,
                "recon_error_mean": mean_err,
                "recon_error_std": std,
                "n_subjects": n_subj,
                "total_windows": total_w
            })
        df_overall = pd.DataFrame(rows).sort_values("K")
        out_overall = os.path.join(os.path.join(FEATURES_DIR, engine), f"recon_error_overall_{engine}.csv")
        df_overall.to_csv(out_overall, index=False)
        print(f"[RECON] overall {engine}:\n{df_overall.to_string(index=False)}")
        print(f"[OK] wrote {out_overall}")

if __name__ == "__main__":
    mne.set_log_level("WARNING")
    main()