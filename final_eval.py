#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, sys, re, json, math, importlib, importlib.util, warnings
from pathlib import Path
from typing import Optional, Tuple, Dict, Any, List

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image

from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score, accuracy_score
from sklearn.exceptions import UndefinedMetricWarning

# -------- optional timm (for some ViTs) ----------
try:
    import timm
except Exception:
    timm = None

# ---- silence noisy warnings from sklearn during bootstraps ----
warnings.filterwarnings("ignore", category=UndefinedMetricWarning)
warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")

# ==================== GLOBAL CONFIG ====================
SPLIT = "test"
N_BOOT = 1000
ALPHA = 0.05
ECE_BINS = 15
BATCH_SIZE = 128
NUM_WORKERS = 4

EXCLUDE_DIRS = {
    ".git", ".hg", ".svn", "__pycache__", "venv", ".venv", "env", ".mypy_cache",
    "node_modules", "build", "dist", "logs", "wandb", "lightning_logs", "tensorboard",
    "features", "datasets", "dataset", "images", "image_cache", "cache"
}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

LINE = "-" * 72

# ==================== IO helpers ====================

def project_root() -> Path:
    # This assumes your script is in a 'src' folder, e.g., /.../Project/src/eval2.py
    # It will return /.../Project/
    return Path(__file__).resolve().parent.parent

def discover_runs(root: Path) -> List[Path]:
    hits: List[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in EXCLUDE_DIRS and not d.startswith(".")]
        if "best.ckpt" in filenames or "best_calibrated.ckpt" in filenames:
            hits.append(Path(dirpath))
    hits = sorted({p.resolve() for p in hits})
    return list(hits)

def resolve_manifest_for_run(run_dir: Path) -> Optional[str]:
    candidates = [
        run_dir / "manifest_used.csv",
        run_dir / "FINAL_manifest.csv",
        run_dir / "manifest.csv",
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    up = run_dir.parent
    for name in ["manifest_used.csv", "FINAL_manifest.csv", "manifest.csv"]:
        c = up / name
        if c.exists():
            return str(c)
    root = project_root()
    finals = list(root.glob("**/FINAL_manifest.csv"))
    if len(finals) == 1:
        return str(finals[0])
    manis = list(root.glob("**/*manifest*.csv"))
    if len(manis) == 1:
        return str(manis[0])
    return None

def load_arch_from_summary(run_dir: Path) -> Tuple[Optional[str], Dict[str, Any]]:
    cfg: Dict[str, Any] = {}
    arch = None
    summ = run_dir / "training_summary.json"
    if summ.exists():
        try:
            js = json.loads(summ.read_text())
            arch = js.get("arch", None)
            cfg = js.get("model_kwargs", {}) or {}
            # carry across common fields if present
            for k in ["extra_fc", "fc_hidden", "fc_dropout", "width", "dropout",
                      "img_size", "in_ch", "in_chans", "vit_backend", "timm_name"]:
                if k in js:
                    cfg[k] = js[k]
        except Exception:
            pass
    return arch, cfg

def normalize_arch_name(a: Optional[str]) -> str:
    if a is None: return "vgg16_bn"
    amap = {
        "vgg": "vgg16_bn",
        "vgg16": "vgg16_bn",
        "resent18": "resnet18",
        "vit": "vit_b_16",
        "lightcnn(dsconv)": "lightcnn",
        "lightcnn_dsconv": "lightcnn",
    }
    al = a.lower()
    return amap.get(al, al)

def infer_arch_from_name(run_name: str) -> Optional[str]:
    n = run_name.lower()
    if "inception" in n: return "inception_v3"
    if "lightcnn" in n: return "lightcnn"
    if "vgg" in n: return "vgg16_bn"
    if "resnet34" in n or "rn34" in n: return "resnet34"
    if "resnet18" in n or "rn18" in n or "resent18" in n: return "resnet18"
    if "vit" in n:
        if "vit_base_patch16_224" in n: return "timm/vit_base_patch16_224"
        if "b32" in n or "b_32" in n: return "vit_b_32"
        if "b16" in n or "b_16" in n or "patch16" in n: return "vit_b_16"
        if "l32" in n or "l_32" in n: return "vit_l_32"
        if "l16" in n or "l_16" in n: return "vit_l_16"
        return "vit_b_16"
    if "timm" in n and "vit_base_patch16_224" in n: return "timm/vit_base_patch16_224"
    return None

# ==================== Data module ====================

def make_eval_tfm(arch_name: str = ""):
    size = (299, 299) if "inception_v3" in arch_name.lower() else (224, 224)
    return transforms.Compose([
        transforms.Resize(size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

class ManifestImageDataset(Dataset):
    """manifest CSV needs: image_path, subject, label, split"""
    def __init__(self, manifest_csv: str, split: str, label2idx: Dict[str,int], tfm=None):
        df = pd.read_csv(manifest_csv)
        df = df[df["split"].str.lower()==split.lower()].reset_index(drop=True)
        self.items = [{
            "path": str(r["image_path"]),
            "subject": str(r["subject"]),
            "label": label2idx[str(r["label"])]
        } for _, r in df.iterrows()]
        self.tfm = tfm
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        it = self.items[i]
        img = Image.open(it["path"]).convert("RGB")
        if self.tfm: img = self.tfm(img)
        return img, it["label"], it["subject"]

# ==================== Built-in LightCNN ====================

class DSConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, dilation=1):
        super().__init__()
        padding = dilation
        self.dw = nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=padding, dilation=dilation, groups=in_ch, bias=False)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)
    def forward(self, x):
        x = self.dw(x); x = self.pw(x); x = self.bn(x); x = self.act(x)
        return x

class LightCNN(nn.Module):
    def __init__(self, num_classes: int = 3, in_chans: int = 3, width: int = 32, dropout: float = 0.3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_chans, width, 3, 1, 1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
        )
        self.stage1 = nn.Sequential(DSConvBlock(width,   width,   1),
                                     DSConvBlock(width,   width*2, 2))
        self.stage2 = nn.Sequential(DSConvBlock(width*2, width*2, 1),
                                     DSConvBlock(width*2, width*4, 2))
        self.stage3 = nn.Sequential(DSConvBlock(width*4, width*4, 1),
                                     DSConvBlock(width*4, width*8, 2))
        self.stage4 = nn.Sequential(DSConvBlock(width*8, width*8, 1),
                                     DSConvBlock(width*8, width*8, 2))
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1,1)),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(width*8, num_classes)
        )
    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x); x = self.stage2(x)
        x = self.stage3(x); x = self.stage4(x)
        x = self.head(x)
        return x

# ==================== ViT backend key sniffers ====================

def _is_timm_vit_state_dict_keys(keys: List[str]) -> bool:
    for k in keys:
        if k.startswith("cls_token") or k.startswith("pos_embed") or k.startswith("patch_embed.") \
           or k.startswith("blocks.") or k.startswith("norm") or k.startswith("head"):
            return True
    return False

def _is_torchvision_vit_state_dict_keys(keys: List[str]) -> bool:
    for k in keys:
        if k.startswith("class_token") or k.startswith("conv_proj") \
           or k.startswith("encoder.") or k.startswith("heads.head"):
            return True
    return False

# ==================== Model builder ====================

def build_model(arch: str, n_classes: int, extra_cfg: dict | None = None):
    a = (arch or "").lower()
    extra_cfg = extra_cfg or {}

    # --- ResNets ---
    if a.startswith("resnet18"):
        m = models.resnet18(weights=None)
        m.fc = nn.Linear(m.fc.in_features, n_classes)
        return m
    if a.startswith("resnet34"):
        m = models.resnet34(weights=None)
        m.fc = nn.Linear(m.fc.in_features, n_classes)
        return m

    # --- VGG16-BN ---
    if a.startswith("vgg16"):
        m = models.vgg16_bn(weights=None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n_classes)
        return m
    
    # --- Inception V3 ---
    if a.startswith("inception_v3"):
        m = models.inception_v3(weights=None, aux_logits=False)
        m.fc = nn.Linear(m.fc.in_features, n_classes)
        return m

    # --- ViT (torchvision first, then timm fallback) ---
    if a.startswith("vit"):
        backend = (extra_cfg or {}).get("vit_backend", "auto")

        # Torchvision path
        def _try_tv():
            tv_try = []
            if "b_32" in a: tv_try = ["vit_b_32"]
            elif "l_16" in a: tv_try = ["vit_l_16"]
            elif "l_32" in a: tv_try = ["vit_l_32"]
            elif "b_16" in a: tv_try = ["vit_b_16"]
            else:
                tv_try = ["vit_b_16", "vit_b_32", "vit_l_16", "vit_l_32"]
            for v in tv_try:
                if hasattr(models, v):
                    ctor = getattr(models, v)
                    m = ctor(weights=None)
                    m.heads.head = nn.Linear(m.heads.head.in_features, n_classes)
                    return m
            return None

        # TIMM path
        def _try_timm():
            if timm is None:
                raise RuntimeError("timm not installed; cannot build timm ViT. Try: pip install timm")
            timm_name = (extra_cfg or {}).get("timm_name")
            if timm_name is None:
                timm_name = "vit_small_patch16_224" if ("s16" in a or "small" in a) else "vit_base_patch16_224"
            return timm.create_model(timm_name, pretrained=False, num_classes=n_classes)

        if backend == "torchvision":
            m = _try_tv()
            if m is None:
                raise RuntimeError("Torchvision ViT requested but not available in this torchvision version.")
            return m
        elif backend == "timm":
            return _try_timm()
        else:
            # auto: try tv, then timm
            m = _try_tv()
            if m is not None: return m
            return _try_timm()

    # --- LightCNN (your custom model) ---
    if a.startswith("lightcnn"):
        width   = int(extra_cfg.get("width", 32))
        in_ch   = int(extra_cfg.get("in_chans", 3))
        dropout = float(extra_cfg.get("dropout", 0.3))
        m = LightCNN(num_classes=n_classes, in_chans=in_ch, width=width, dropout=dropout)
        return m

    raise ValueError(f"Unknown arch: {arch}")

def dynamic_import(spec: str):
    if spec.startswith("py:"):
        path, cls = spec[3:].split(":", 1)
        path = Path(path).expanduser().resolve()
        modname = path.stem + "_dyn"
        s = importlib.util.spec_from_file_location(modname, str(path))
        if s is None or s.loader is None:
            raise ImportError(f"Cannot import from {path}")
        m = importlib.util.module_from_spec(s)
        s.loader.exec_module(m)
        return getattr(m, cls)
    else:
        mod, cls = spec.split(":", 1)
        module = importlib.import_module(mod)
        return getattr(module, cls)

# ==================== Metrics & stats ====================

def expected_calibration_error(subj_prob, subj_true, n_bins=15):
    conf = subj_prob.max(axis=1)
    pred = subj_prob.argmax(axis=1)
    correct = (pred == subj_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i+1]
        in_bin = (conf >= lo) & (conf <= hi) if i == 0 else (conf > lo) & (conf <= hi)
        if not np.any(in_bin): continue
        ece += (in_bin.mean()) * abs(correct[in_bin].mean() - conf[in_bin].mean())
    return float(ece)

def _phi(x):  # Normal CDF
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

def _ppf(p):
    if p <= 0.0 or p >= 1.0: raise ValueError("p in (0,1)")
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
          1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
          6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
          -2.549732539343734e+00,  4.374664141464968e+00,  2.938163982698783e+00]
    d = [ 7.784695709041462e-03,  3.224671290700398e-01,  2.445134137142996e+00,
           3.754408661907416e+00]
    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        x = (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / \
            (((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1))
    elif p <= phigh:
        q = p - 0.5; r = q*q
        x = (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5]) * q / \
            (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1)
    else:
        q = math.sqrt(-2 * math.log(1 - p))
        x = -(((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / \
             (((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1))
    x -= (_phi(x) - p) / (math.exp(-0.5 * x * x) / math.sqrt(2 * math.pi))
    return x

def bca_ci(stat_fn, n, n_boot=N_BOOT, alpha=ALPHA, rng=None):
    rng = np.random.default_rng(rng)
    idx = np.arange(n)
    theta_hat = float(stat_fn(idx))
    if not np.isfinite(theta_hat): return theta_hat, theta_hat, theta_hat
    boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        samp = rng.choice(idx, size=n, replace=True)
        v = float(stat_fn(samp))
        boots[b] = v
    boots = boots[np.isfinite(boots)]
    if boots.size == 0: return theta_hat, theta_hat, theta_hat
    p0 = np.mean(boots < theta_hat)
    eps = 1e-12
    if p0 <= 0.0 or p0 >= 1.0: z0 = 0.0
    else: z0 = _ppf(p0)
    thetas_j = np.empty(n, dtype=float)
    for i in range(n):
        loo = np.delete(idx, i)
        thetas_j[i] = float(stat_fn(loo))
    thetas_j = thetas_j[np.isfinite(thetas_j)]
    if thetas_j.size == 0: a = 0.0
    else:
        theta_dot = np.mean(thetas_j)
        num = np.sum((theta_dot - thetas_j) ** 3)
        den = 6.0 * (np.sum((theta_dot - thetas_j) ** 2) ** 1.5 + 1e-12)
        a = num / den if den != 0.0 else 0.0
    zalpha_lo = _ppf(alpha / 2.0); zalpha_hi = _ppf(1.0 - alpha / 2.0)
    adj_lo = _phi(z0 + (z0 + zalpha_lo) / max(eps, (1 - a * (z0 + zalpha_lo))))
    adj_hi = _phi(z0 + (z0 + zalpha_hi) / max(eps, (1 - a * (z0 + zalpha_hi))))
    adj_lo = float(np.clip(adj_lo, eps, 1 - eps))
    adj_hi = float(np.clip(adj_hi, eps, 1 - eps))
    lo = np.nanquantile(boots, adj_lo); hi = np.nanquantile(boots, adj_hi)
    return theta_hat, float(lo), float(hi)

def _compute_midrank(x):
    J = np.argsort(x); Z = x[J]; N = len(x); T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]: j += 1
        T[i:j] = 0.5*(i + j - 1) + 1
        i = j
    T2 = np.empty(N, dtype=float); T2[J] = T; return T2

def _fast_delong(y_true_binary, scores):
    y_true_binary = np.asarray(y_true_binary, dtype=int)
    scores = np.asarray(scores, dtype=float)
    pos = scores[y_true_binary == 1]; neg = scores[y_true_binary == 0]
    m, n = len(pos), len(neg)
    if m == 0 or n == 0: raise ValueError("Need both positives and negatives for AUROC/DeLong.")
    all_scores = np.concatenate([pos, neg]); V = _compute_midrank(all_scores)
    Vp = V[:m]; Vn = V[m:]
    auc = (Vp.sum() - m*(m+1)/2.0) / (m*n)
    sx = (Vp - (m+1)/2.0) / n; sy = (Vn - (m+1)/2.0) / n
    var = ( (sx.var(ddof=1) / m) + (sy.var(ddof=1) / n) )
    return float(auc), float(var)

def delong_test(y_true_binary, scores_A, scores_B):
    aucA, varA = _fast_delong(y_true_binary, scores_A)
    aucB, varB = _fast_delong(y_true_binary, scores_B)
    covAB = 0.0
    var_diff = varA + varB - 2*covAB
    if var_diff <= 1e-12: z = 0.0; p = 1.0
    else:
        z = (aucA - aucB) / math.sqrt(var_diff)
        p = 2.0 * (1.0 - _phi(abs(z)))
    return {"aucA": aucA, "aucB": aucB, "z": float(z), "p": float(p)}

# ==================== ckpt helpers ====================

def _is_raw_state_dict(d):
    return isinstance(d, dict) and len(d) > 0 and all(isinstance(v, torch.Tensor) for v in d.values())

def _strip_module_prefix(state_dict: dict) -> dict:
    if len(state_dict) == 0: return state_dict
    keys = list(state_dict.keys())
    if all(k.startswith("module.") for k in keys):
        return {k[len("module."):]: v for k, v in state_dict.items()}
    return state_dict

def _extract_state_dict(ckpt_obj):
    if _is_raw_state_dict(ckpt_obj): return ckpt_obj, "<raw>"
    if not isinstance(ckpt_obj, dict):
        if hasattr(ckpt_obj, "state_dict"): return ckpt_obj.state_dict(), "<module.state_dict()>"
        return None, None
    CANDIDATE_KEYS = ["model", "state_dict", "model_state_dict", "model_state", "weights", "params", "module", "net", "network"]
    for k in CANDIDATE_KEYS:
        if k in ckpt_obj:
            val = ckpt_obj[k]
            if _is_raw_state_dict(val): return val, k
            if hasattr(val, "state_dict"): return val.state_dict(), f"{k}.state_dict()"
    for v in ckpt_obj.values():
        if _is_raw_state_dict(v): return v, "<nested>"
        if hasattr(v, "state_dict"): return v.state_dict(), "<nested>.state_dict()"
    return None, None

def _recover_label2idx(run_dir: Path, ckpt_obj, manifest_path: Optional[str]) -> Optional[dict]:
    if isinstance(ckpt_obj, dict) and "label2idx" in ckpt_obj and isinstance(ckpt_obj["label2idx"], dict):
        return ckpt_obj["label2idx"]
    j = run_dir / "label2idx.json"
    if j.exists():
        try: return json.loads(j.read_text())
        except Exception: pass
    if manifest_path:
        try:
            df = pd.read_csv(manifest_path)
            classes = sorted([str(x) for x in df["label"].unique().tolist()])
            return {c: i for i, c in enumerate(classes)}
        except Exception: pass
    return None

def guess_lightcnn_cfg_from_state_dict(state_dict: dict) -> dict:
    width = None; in_chans = 3
    w = state_dict.get("stem.0.weight", None)
    if isinstance(w, torch.Tensor) and w.ndim == 4:
        width = int(w.shape[0]); in_chans = int(w.shape[1])
    if width is None:
        wbn = state_dict.get("stem.1.weight", None)
        if isinstance(wbn, torch.Tensor) and wbn.ndim == 1:
            width = int(wbn.shape[0])
    if width is None:
        wfc = state_dict.get("head.3.weight", None)
        if isinstance(wfc, torch.Tensor) and wfc.ndim == 2:
            in_features = int(wfc.shape[1])
            if in_features % 8 == 0:
                width = in_features // 8
    if width is None: return {}
    return {"width": width, "in_chans": in_chans}

def parse_cfg_from_run_name(name: str) -> dict:
    cfg = {}
    m = re.search(r"[Ww][^0-9]*([0-9]{2,3})", name)
    if m:
        try: cfg["width"] = int(m.group(1))
        except Exception: pass
    m = re.search(r"[Dd][Oo][^0-9]*([0-9]+(?:\.[0-9]+)?)", name)
    if m:
        try: cfg["dropout"] = float(m.group(1))
        except Exception: pass
    return cfg

# ==================== Eval core ====================

@torch.no_grad()
def collect_predictions(model, loader, device):
    model.eval()
    all_true, all_prob, all_subj = [], [], []
    for xb, yb, sb in loader:
        xb = xb.to(device)
        logits = model(xb)
        # Handle InceptionV3's tuple output during training
        if isinstance(logits, tuple):
            logits = logits[0]
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        all_prob.append(probs)
        all_true.append(yb.numpy())
        all_subj.extend(list(sb))
    y_true = np.concatenate(all_true)
    y_prob = np.vstack(all_prob)
    return y_true, y_prob, np.array(all_subj)

def aggregate_by_subject(y_true, y_prob, subjects, n_classes):
    df = pd.DataFrame({"subject": subjects, "y_true": y_true})
    prob_cols = [f"p{c}" for c in range(n_classes)]
    df_prob = pd.DataFrame(y_prob, columns=prob_cols)
    df = pd.concat([df, df_prob], axis=1)
    g = df.groupby("subject", sort=False)
    subj_prob = g[prob_cols].mean().values
    subj_true = g["y_true"].agg(lambda x: np.bincount(x).argmax()).values
    subj_pred = subj_prob.argmax(1)
    subj_ids = g.size().index.to_numpy()
    return subj_ids, subj_true, subj_prob, subj_pred

def eval_one_run(run_dir: Path, device: torch.device) -> Optional[Dict[str,Any]]:
    # choose ckpt
    ckpt_path = run_dir / "best.ckpt"
    if not ckpt_path.exists():
        alt = run_dir / "best_calibrated.ckpt"
        if alt.exists(): ckpt_path = alt
    if not ckpt_path.exists():
        print(f"[SKIP] {run_dir.name}: no best.ckpt / best_calibrated.ckpt found."); return None

    # load ckpt
    try: ckpt_obj = torch.load(ckpt_path, map_location="cpu")
    except Exception as e:
        print(f"[SKIP] {run_dir.name}: can't load checkpoint ({e})."); return None

    manifest = resolve_manifest_for_run(run_dir)

    # pull state dict
    state_dict, sd_key = _extract_state_dict(ckpt_obj)
    if state_dict is None:
        print(f"[SKIP] {run_dir.name}: unable to find a state_dict inside checkpoint."); return None
    state_dict = _strip_module_prefix(state_dict)
    print(f"[INFO] {run_dir.name}: using state_dict from {sd_key}")
    sd_keys = list(state_dict.keys())

    # recover labels
    label2idx = _recover_label2idx(run_dir, ckpt_obj, manifest)
    if label2idx is None:
        print(f"[SKIP] {run_dir.name}: cannot recover label2idx."); return None
    idx2label = {v: k for k, v in label2idx.items()}
    n_classes = len(idx2label)

    # resolve arch + cfg
    arch, cfg = load_arch_from_summary(run_dir)
    if arch is None:
        guess = infer_arch_from_name(str(run_dir))
        if guess is None:
            print(f"[SKIP] {run_dir.name}: can't infer arch."); return None
        arch = guess
    cfg = dict(cfg or {})
    
    arch_norm = normalize_arch_name(arch)

    # LightCNN width/drop inference
    if arch_norm == "lightcnn":
        name_hints = parse_cfg_from_run_name(str(run_dir))
        inferred = guess_lightcnn_cfg_from_state_dict(state_dict)
        for d in (name_hints, inferred):
            for k, v in d.items():
                if k not in cfg: cfg[k] = v
        cfg.setdefault("dropout", 0.5)

    # If ViT: infer backend from keys (timm vs torchvision)
    if arch_norm.startswith("vit"):
        vit_backend_hint = None
        timm_name_hint = None
        if _is_timm_vit_state_dict_keys(sd_keys):
            vit_backend_hint = "timm"
            if "pos_embed" in state_dict and isinstance(state_dict["pos_embed"], torch.Tensor):
                D = state_dict["pos_embed"].shape[-1]
                timm_name_hint = "vit_small_patch16_224" if D <= 384 else "vit_base_patch16_224"
            elif "s16" in run_dir.name.lower() or "small" in run_dir.name.lower():
                timm_name_hint = "vit_small_patch16_224"
            else:
                timm_name_hint = "vit_base_patch16_224"
        elif _is_torchvision_vit_state_dict_keys(sd_keys):
            vit_backend_hint = "torchvision"

        if vit_backend_hint:
            cfg["vit_backend"] = vit_backend_hint
            if timm_name_hint:
                cfg["timm_name"] = timm_name_hint

    # build and load
    try:
        model = build_model(arch_norm, n_classes, extra_cfg=cfg).to(device)
        
        # *** THIS IS THE FIX ***
        # Use strict=False for ViT and InceptionV3 to handle missing/extra keys
        if arch_norm.startswith("vit") or arch_norm.startswith("inception_v3"):
            model.load_state_dict(state_dict, strict=False)
        else:
            model.load_state_dict(state_dict, strict=True)
            
    except RuntimeError as e:
        if arch_norm == "lightcnn" and "size mismatch" in str(e).lower():
            inferred = guess_lightcnn_cfg_from_state_dict(state_dict) or {}
            if inferred:
                cfg.update(inferred)
                print(f"[WARN] {run_dir.name}: retrying LightCNN with inferred cfg {inferred}")
                model = build_model(arch_norm, n_classes, extra_cfg=cfg).to(device)
                model.load_state_dict(state_dict, strict=True)
            else:
                print(f"[SKIP] {run_dir.name}: model rebuild/load failed ({e})."); return None
        else:
            # Print the error for any other model (like Inception)
            print(f"[SKIP] {run_dir.name}: model rebuild/load failed ({e})."); return None

    # dataset/loader
    ds = ManifestImageDataset(manifest, split=SPLIT, label2idx=label2idx, tfm=make_eval_tfm(arch_norm))
    if len(ds) == 0:
        print(f"[SKIP] {run_dir.name}: manifest has no samples for split='{SPLIT}'."); return None
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available())

    # predictions
    y_true, y_prob, subjects = collect_predictions(model, loader, device=device)
    subj_ids, subj_true, subj_prob, subj_pred = aggregate_by_subject(y_true, y_prob, subjects, n_classes)

    # metrics
    labels_all = list(range(n_classes))
    acc = accuracy_score(subj_true, subj_pred) 
    bal_acc = balanced_accuracy_score(subj_true, subj_pred)
    mac_f1 = f1_score(subj_true, subj_pred, average="macro", labels=labels_all, zero_division=0)

    aurocs = {}
    for k in range(n_classes):
        y_bin = (subj_true == k).astype(int)
        try: aurocs[idx2label[k]] = roc_auc_score(y_bin, subj_prob[:, k])
        except Exception: aurocs[idx2label[k]] = float("nan")

    ece = expected_calibration_error(subj_prob, subj_true, n_bins=ECE_BINS)

    # BCa CIs
    S = len(subj_true)
    rng = np.random.default_rng(1337)
    def stat_acc(idx): return accuracy_score(subj_true[idx], subj_pred[idx]) 
    def stat_balacc(idx): return balanced_accuracy_score(subj_true[idx], subj_pred[idx])
    def stat_macroF1(idx, labels_all=labels_all): return f1_score(subj_true[idx], subj_pred[idx], average="macro", labels=labels_all, zero_division=0)
    def stat_ece(idx): return expected_calibration_error(subj_prob[idx], subj_true[idx], n_bins=ECE_BINS)

    acc_hat, acc_lo, acc_hi = bca_ci(stat_acc, S, n_boot=N_BOOT, alpha=ALPHA, rng=rng) 
    balA_hat, balA_lo, balA_hi = bca_ci(stat_balacc, S, n_boot=N_BOOT, alpha=ALPHA, rng=rng)
    macF1_hat, macF1_lo, macF1_hi = bca_ci(stat_macroF1, S, n_boot=N_BOOT, alpha=ALPHA, rng=rng)
    ece_hat, ece_lo, ece_hi = bca_ci(stat_ece, S, n_boot=N_BOOT, alpha=ALPHA, rng=rng)

    auroc_ci = {}
    for k in range(n_classes):
        yk = (subj_true == k).astype(int)
        def stat_auc(idx, k=k):
            yi = yk[idx]; si = subj_prob[idx, k]
            if yi.max() == yi.min(): return np.nan
            return roc_auc_score(yi, si)
        try:
            a_hat, a_lo, a_hi = bca_ci(stat_auc, S, n_boot=N_BOOT, alpha=ALPHA, rng=rng)
        except Exception:
            a_hat, a_lo, a_hi = aurocs[idx2label[k]], np.nan, np.nan
        auroc_ci[idx2label[k]] = {"auc": aurocs[idx2label[k]], "lo": a_lo, "hi": a_hi}

    # save per-subject preds
    out_df = pd.DataFrame({
        "subject": subj_ids,
        "y_true": [idx2label[int(x)] for x in subj_true],
        "y_pred": [idx2label[int(x)] for x in subj_pred],
        **{f"prob_{idx2label[k]}": subj_prob[:,k] for k in range(n_classes)}
    })
    out_df.to_csv(run_dir / f"subject_preds_{SPLIT}.csv", index=False)

    # save summary
    results = {
        "split": SPLIT,
        "n_subjects": int(S),
        "arch": arch_norm,
        "primary": {
            "accuracy": {"value": acc, "bca": [acc_lo, acc_hi]}, 
            "balanced_accuracy": {"value": bal_acc, "bca": [balA_lo, balA_hi]},
            "macro_f1": {"value": mac_f1, "bca": [macF1_lo, macF1_hi]},
        },
        "secondary": {
            "ece": {"value": ece, "bca": [ece_lo, ece_hi]},
            "auroc_ovr": aurocs,
            "auroc_bca": auroc_ci
        }
    }
    (run_dir / f"subject_eval_{SPLIT}.json").write_text(json.dumps(results, indent=2))

    # print nicely 
    print(f"[{run_dir.name}] {SPLIT}: Acc={acc:.4f} (CI {acc_lo:.4f}–{acc_hi:.4f}), "
          f"BalAcc={bal_acc:.4f} (CI {balA_lo:.4f}–{balA_hi:.4f}), "
          f"MacroF1={mac_f1:.4f} (CI {macF1_lo:.4f}–{macF1_hi:.4f})")
    print(f"    ECE={ece:.4f} (CI {ece_lo:.4f}–{ece_hi:.4f})")
    
    print(f"    CIs via {N_BOOT}x BCa over subjects")
    for label, d in auroc_ci.items():
        auc = d["auc"]; lo = d["lo"]; hi = d["hi"]
        if np.isfinite(auc) and np.isfinite(lo) and np.isfinite(hi):
            print(f"    AUROC[{label}]: {auc:.4f} (CI {lo:.4f}–{hi:.4f})")
        else:
            print(f"    AUROC[{label}]: {auc}")
    print(f"    saved: {run_dir / f'subject_eval_{SPLIT}.json'}")
    print(f"    saved: {run_dir / f'subject_preds_{SPLIT}.csv'}")
    print(LINE + "\n")

    return {
        "run": str(run_dir), # <-- Pass the full path
        "subj_ids": subj_ids,
        "subj_true": subj_true,
        "subj_pred": subj_pred,
        "subj_prob": subj_prob,
        "idx2label": idx2label,
        "results": results
    }

def pairwise_compare(A, B, split=SPLIT):
    corrA = (A["subj_true"] == A["subj_pred"])
    corrB = (B["subj_true"] == B["subj_pred"])

    # align subjects if necessary
    if not np.array_equal(A["subj_ids"], B["subj_ids"]):
        amap = {s: i for i, s in enumerate(A["subj_ids"])}
        bmap = {s: i for i, s in enumerate(B["subj_ids"])}
        common = [s for s in A["subj_ids"] if s in bmap]
        if len(common) == 0:
            return {
                "split": split,
                "mcnemar": {"b": 0, "c": 0, "chi2": 0.0, "p": 1.0},
                "delong_per_class": {}
            }
        Aidx = np.array([amap[s] for s in common])
        Bidx = np.array([bmap[s] for s in common])
        corrA = corrA[Aidx]; corrB = corrB[Bidx]
        subj_prob_A = A["subj_prob"][Aidx]; subj_prob_B = B["subj_prob"][Bidx]; subj_true = A["subj_true"][Aidx]
    else:
        subj_prob_A = A["subj_prob"]; subj_prob_B = B["subj_prob"]; subj_true = A["subj_true"]

    # McNemar (with continuity correction)
    b = int(np.sum((corrA) & (~corrB)))
    c = int(np.sum((~corrA) & (corrB)))
    if b + c == 0:
        chi2, p_mcn = 0.0, 1.0
    else:
        chi2 = ((abs(b - c) - 1) ** 2) / (b + c)
        p_mcn = 1.0 - (math.erf(math.sqrt(chi2 / 2.0)))

    # DeLong per class
    delong = {}
    n_classes = len(A["idx2label"])
    for k in range(n_classes):
        label = A["idx2label"][k]
        y_bin = (subj_true == k).astype(int)
        try:
            res = delong_test(y_bin, subj_prob_A[:, k], subj_prob_B[:, k])
        except Exception as e:
            res = {"error": str(e)}
        delong[label] = res

    return {
        "split": split,
        "mcnemar": {"b": b, "c": c, "chi2": chi2, "p": p_mcn},
        "delong_per_class": delong
    }

def create_summary_csv(evals: List[Dict[str, Any]], output_dir: Path):
    """Consolidates metrics from all evaluated models into a single CSV file."""
    if not evals:
        return

    all_model_metrics = []
    for ev in evals:
        model_name = Path(ev['run']).name
        model_dir = str(ev['run']) # <-- MODIFIED: Get full path from 'run' key
        data = ev['results']

        metrics = {
            'model': model_name,
            'directory': model_dir, # <-- MODIFIED: Add directory column
            'n_subjects': data.get('n_subjects'),
            'accuracy': data['primary']['accuracy']['value'], 
            'acc_ci_low': data['primary']['accuracy']['bca'][0], 
            'acc_ci_high': data['primary']['accuracy']['bca'][1], 
            'balanced_accuracy': data['primary']['balanced_accuracy']['value'],
            'bal_acc_ci_low': data['primary']['balanced_accuracy']['bca'][0],
            'bal_acc_ci_high': data['primary']['balanced_accuracy']['bca'][1],
            'macro_f1': data['primary']['macro_f1']['value'],
            'macro_f1_ci_low': data['primary']['macro_f1']['bca'][0],
            'macro_f1_ci_high': data['primary']['macro_f1']['bca'][1],
            'ece': data['secondary']['ece']['value'],
            'ece_ci_low': data['secondary']['ece']['bca'][0],
            'ece_ci_high': data['secondary']['ece']['bca'][1],
        }

        for class_name, auroc_value in data['secondary']['auroc_ovr'].items():
            metrics[f'auroc_{class_name}'] = auroc_value

        all_model_metrics.append(metrics)

    summary_df = pd.DataFrame(all_model_metrics)

    if 'balanced_accuracy' in summary_df.columns:
        summary_df = summary_df.sort_values(by='balanced_accuracy', ascending=False)
    
    # <-- MODIFIED: Re-order columns to put directory after model name
    if 'directory' in summary_df.columns:
        cols = list(summary_df.columns)
        # Move 'directory' to be the second column
        cols.insert(1, cols.pop(cols.index('directory')))
        summary_df = summary_df[cols]

    # Use the provided output_dir, which is now the project root
    output_filename = output_dir / "all_models_evaluation_summary.csv"
    summary_df.to_csv(output_filename, index=False, float_format='%.4f')

    print("\n" + LINE)
    print(" " * 20 + "ALL MODELS EVALUATION SUMMARY")
    print(LINE)
    print(summary_df.to_string())
    print(LINE)
    print(f"\n[SUMMARY] Successfully created consolidated results file: '{output_filename}'")
    print(LINE + "\n")


def main():
    root = project_root() 
    print(f"[INFO] Project root: {root}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        print(f"[INFO] Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("[INFO] Using CPU")

    print("Secondary: class-wise AUROC (one-vs-rest), ECE.")
    print(f"Confidence intervals: {N_BOOT}x BCa bootstrap over subjects.")
    print("Significance: McNemar on subject-level predictions vs baselines; DeLong for AUROC.")

    runs = discover_runs(root)
    if not runs:
        print("[WARN] No run folders (with best.ckpt) found under this project.")
        sys.exit(0)

    print(f"[INFO] Found {len(runs)} run(s):")
    for r in runs:
        print("    -", r.relative_to(root))

    evals = []
    for rd in runs:
        print(f"\n=== Evaluating: {rd.name} ===")
        ev = eval_one_run(rd, device)
        if ev is not None:
            evals.append(ev)

    if evals:
        create_summary_csv(evals, root)
    
    if len(evals) < 2:
        print("[INFO] <2 successful runs evaluated; skipping pairwise comparisons.")
        return

    print(f"[INFO] Running pairwise comparisons across {len(evals)} runs ...")
    
    for i in range(len(evals)):
        for j in range(i + 1, len(evals)):
            A, B = evals[i], evals[j]
            comp = pairwise_compare(A, B, split=SPLIT)
            out = root / f"compare__{Path(A['run']).name}__vs__{Path(B['run']).name}__{SPLIT}.json"
            out.write_text(json.dumps(comp, indent=2))
            print(f"[COMPARE] {Path(A['run']).name} vs {Path(B['run']).name}: "
                  f"McNemar p={comp['mcnemar']['p']:.4g} (b={comp['mcnemar']['b']}, c={comp['mcnemar']['c']})")
            dl = comp.get("delong_per_class", {})
            for cls_label, res in dl.items():
                if isinstance(res, dict) and ("p" in res or "error" in res):
                    if "error" in res:
                        print(f"    DeLong[{cls_label}]: error: {res['error']}")
                    else:
                        print(f"    DeLong[{cls_label}]: p={res['p']:.4g}, z={res['z']:.3f}, "
                              f"AUC_A={res['aucA']:.4f}, AUC_B={res['aucB']:.4f}")
            print(LINE)

if __name__ == "__main__":
    main()