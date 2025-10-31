# eval_all_models_subject.py
# Evaluate ALL runs (LightCNN + torchvision/timm) at SUBJECT level with robust aggregation.

import argparse, json, random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, classification_report

# Optional ViT via timm
try:
    import timm
except ImportError:
    print("[WARN] `timm` is not installed. ViT models will not be loadable. (pip install timm)")
    timm = None

# ---------- Constants ----------
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
SEED = 1337

def set_seed(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

# ---------- Dataset ----------
class ManifestImageDataset(Dataset):
    """Read images from a manifest for a split; returns (img, label_idx, subject)."""
    def __init__(self, manifest_csv: Path, split: str, label2idx: dict, tfm=None):
        df = pd.read_csv(manifest_csv)
        df = df[df["split"].str.lower() == split.lower()].reset_index(drop=True)
        self.items = []
        for _, r in df.iterrows():
            lbl = label2idx.get(str(r["label"]))
            if lbl is None: continue
            self.items.append({"path": str(r["image_path"]), "label": int(lbl), "subject": str(r["subject"])})
        self.tfm = tfm
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        it = self.items[i]
        img = Image.open(it["path"]).convert("RGB")
        if self.tfm: img = self.tfm(img)
        return img, it["label"], it["subject"]

# ---------- LightCNN (DSConv) ----------
class DSConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, dilation=1):
        super().__init__()
        padding = dilation
        self.dw = nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=padding,
                            dilation=dilation, groups=in_ch, bias=False)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)
    def forward(self, x):
        return self.act(self.bn(self.pw(self.dw(x))))

class LightCNN(nn.Module):
    """stem -> 4 stages (2 DS blocks each) -> GAP -> Dropout -> Linear"""
    def __init__(self, num_classes=3, in_chans=3, width=32, dropout=0.3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_chans, width, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
        )
        self.stage1 = nn.Sequential(DSConvBlock(width,   width,   stride=1),
                                     DSConvBlock(width, width*2, stride=2))
        self.stage2 = nn.Sequential(DSConvBlock(width*2, width*2, stride=1),
                                     DSConvBlock(width*2, width*4, stride=2))
        self.stage3 = nn.Sequential(DSConvBlock(width*4, width*4, stride=1),
                                     DSConvBlock(width*4, width*8, stride=2))
        self.stage4 = nn.Sequential(DSConvBlock(width*8, width*8, stride=1),
                                     DSConvBlock(width*8, width*8, stride=2))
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
        return self.head(x)

# ---------- Run discovery ----------
def find_runs(root: Path) -> list[Path]:
    """Any directory with label2idx + manifest + (best.ckpt or best_calibrated.ckpt)."""
    runs = []
    for p in root.rglob("*"):
        if not p.is_dir(): continue
        has_labels   = (p / "label2idx.json").exists()
        has_manifest = (p / "manifest_used.csv").exists()
        has_ckpt     = (p / "best_calibrated.ckpt").exists() or (p / "best.ckpt").exists()
        if has_labels and has_manifest and has_ckpt:
            runs.append(p)
    return runs

# ---------- Arch detection + model loading ----------
def _read_any_json(run_dir: Path, names=("args.json","hyperparams.json","training_summary.json")):
    for n in names:
        path = run_dir / n
        if path.exists():
            try:
                return json.load(open(path))
            except Exception:
                pass
    return {}

def _detect_arch(run_dir: Path, cfg: dict) -> str:
    # 1) explicit
    arch = str(cfg.get("arch", "")).lower()
    if arch:
        if "lightcnn" in arch or "dsconv" in arch: return "lightcnn"
        for key in ("resnet18","resnet34","vgg16_bn","inception_v3","vit"):
            if key in arch: return key
    # 2) directory hints
    s = str(run_dir).lower()
    if "runs_lightcnn" in s or "lightcnn" in s: return "lightcnn"
    if "resnet34" in s: return "resnet34"
    if "resnet18" in s: return "resnet18"
    if "vgg" in s:     return "vgg16_bn"
    if "inception" in s: return "inception_v3"
    if "vit" in s: return "vit"
    # default
    return "resnet18"

def _img_size_from_cfg(cfg: dict, arch: str) -> int:
    if "img_size" in cfg: 
        try: return int(cfg["img_size"])
        except: pass
    # sensible defaults
    if arch == "inception_v3": return 299
    return 224

def load_model_any(run_dir: Path, device: torch.device):
    cfg = _read_any_json(run_dir)
    arch = _detect_arch(run_dir, cfg)
    label2idx = json.load(open(run_dir / "label2idx.json"))
    num_classes = len(label2idx)

    # Build model
    if arch == "lightcnn":
        width   = int(cfg.get("width", 32))
        dropout = float(cfg.get("dropout", 0.3))
        model = LightCNN(num_classes=num_classes, width=width, dropout=dropout)
    elif arch == "resnet18":
        model = models.resnet18(weights=None, num_classes=num_classes)
    elif arch == "resnet34":
        model = models.resnet34(weights=None, num_classes=num_classes)
    elif arch == "vgg16_bn":
        model = models.vgg16_bn(weights=None, num_classes=num_classes)
    elif arch == "inception_v3":
        model = models.inception_v3(weights=None, num_classes=num_classes, aux_logits=False)
    elif arch == "vit":
        if timm is None:
            raise ModuleNotFoundError("timm required for ViT (pip install timm)")
        model = timm.create_model('vit_small_patch16_224', pretrained=False, num_classes=num_classes)
    else:
        # Fallback
        model = models.resnet18(weights=None, num_classes=num_classes)

    ckpt_path = run_dir / "best_calibrated.ckpt"
    if not ckpt_path.exists(): ckpt_path = run_dir / "best.ckpt"
    ckpt = torch.load(ckpt_path, map_location=device)
    state_dict = ckpt["model"]
    # Strip DataParallel "module."
    if list(state_dict.keys())[0].startswith("module."):
        state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    strict = (arch != "inception_v3")
    model.load_state_dict(state_dict, strict=strict)
    model.to(device).eval()

    temperature = float(ckpt.get("temperature", 1.0))
    img_size = _img_size_from_cfg(cfg, arch)

    return model, label2idx, img_size, temperature, arch, ckpt_path.name

# ---------- Inference ----------
@torch.no_grad()
def run_window_inference(model, loader, device, temperature=1.0, tta_scales: list[int] | None = None):
    use_tta = bool(tta_scales)
    all_probs, all_y, all_subj = [], [], []
    for xb, yb, sb in loader:
        xb = xb.to(device)
        if use_tta:
            outs = []
            for s in tta_scales:
                xrs = torch.nn.functional.interpolate(xb, size=(s, s), mode='bicubic', align_corners=False)
                outs.append(model(xrs))
            logits = torch.stack(outs, 0).mean(0)
        else:
            logits = model(xb)
        probs = F.softmax(logits / temperature, dim=1).cpu().numpy()
        all_probs.append(probs)
        all_y.append(yb.numpy())
        all_subj += list(sb)
    P = np.concatenate(all_probs, axis=0)
    Y = np.concatenate(all_y, axis=0)
    df = pd.DataFrame({"subject": all_subj, "true_label": Y})
    for i in range(P.shape[1]):
        df[f"prob_{i}"] = P[:, i]
    df["max_prob"] = P.max(axis=1)
    return df

def _entropy(p, eps=1e-12):
    p = np.clip(p, eps, 1.0)
    h = -(p * np.log(p)).sum(axis=1)
    return h / np.log(p.shape[1])  # normalized

def aggregate_subject(
    window_df: pd.DataFrame,
    mode: str = "trim_entropy",
    conf_thresh: float = 0.0,
    trim_frac: float = 0.2,
    min_win: int = 6,
    tau2: float | None = None,
):
    """Robust subject aggregation with optional low-confidence filtering and entropy-trim weighting."""
    prob_cols = [c for c in window_df.columns if c.startswith("prob_")]
    n_classes = len(prob_cols)
    recs = []
    for subj, sub in window_df.groupby("subject"):
        sub = sub.sort_values("max_prob", ascending=False)
        # filter by confidence first
        if conf_thresh > 0.0:
            sf = sub[sub["max_prob"] >= conf_thresh]
            if len(sf) >= min_win:
                sub = sf
        if len(sub) < min_win and len(sub) > 0:
            sub = sub.head(min_win)

        P = sub[prob_cols].values
        true_mode = np.bincount(sub["true_label"].astype(int).values).argmax()

        if mode == "vote":
            preds = P.argmax(axis=1)
            pred = np.bincount(preds, minlength=n_classes).argmax()
            agg = P.mean(axis=0)
        elif mode == "max":
            agg = P.max(axis=0); pred = agg.argmax()
        elif mode == "trim":
            k = max(1, int(np.floor(len(P) * (1.0 - trim_frac))))
            agg = P[:k].mean(axis=0); pred = agg.argmax()
        elif mode == "trim_entropy":
            k = max(1, int(np.floor(len(P) * (1.0 - trim_frac))))
            Pk = P[:k]
            ent = _entropy(Pk); w = 1.0 - ent; w = w / (w.sum() + 1e-8)
            agg = (Pk * w[:, None]).sum(axis=0); pred = agg.argmax()
        else:  # mean
            agg = P.mean(axis=0); pred = agg.argmax()

        if tau2 is not None and 2 < n_classes:
            if agg[2] > tau2:
                pred = 2

        row = {"subject": subj, "true_label": int(true_mode), "pred_label": int(pred), "n_windows": int(len(sub))}
        for i in range(n_classes): row[f"prob_{i}"] = float(agg[i])
        recs.append(row)
    return pd.DataFrame.from_records(recs)

# ---------- Evaluation of one run ----------
def evaluate_one_run(run_dir: Path, split: str, device: torch.device,
                      batch_size: int, num_workers: int,
                      agg: str, conf_thresh: float, trim_frac: float, min_win: int, tau2: float | None,
                      tta_scales: list[int], save_subject_csv: bool):
    try:
        model, label2idx, img_size, temperature, arch, ckpt_name = load_model_any(run_dir, device)
    except Exception as e:
        print(f"❌ {run_dir.name}: failed to load ({e})")
        return None

    idx2label = {i: lbl for lbl, i in label2idx.items()}
    manifest = run_dir / "manifest_used.csv"

    tfm = transforms.Compose([
        transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    ds = ManifestImageDataset(manifest, split=split, label2idx=label2idx, tfm=tfm)
    if len(ds) == 0:
        print(f"⚠️  {run_dir.name}: no samples in split '{split}'")
        return None
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    # Window-level inference
    win_df = run_window_inference(model, dl, device, temperature=temperature, tta_scales=tta_scales)
    # Window-level metrics (quick view)
    w_true = win_df["true_label"].values
    w_pred = win_df[[c for c in win_df.columns if c.startswith("prob_")]].values.argmax(axis=1)
    w_acc  = accuracy_score(w_true, w_pred)
    w_f1   = f1_score(w_true, w_pred, average="macro", zero_division=0)

    # Subject-level aggregation
    subj_df = aggregate_subject(win_df, mode=agg, conf_thresh=conf_thresh, trim_frac=trim_frac, min_win=min_win, tau2=tau2)
    s_true = subj_df["true_label"].values
    s_pred = subj_df["pred_label"].values
    s_acc  = accuracy_score(s_true, s_pred)
    s_f1   = f1_score(s_true, s_pred, average="macro", zero_division=0)
    s_bal  = balanced_accuracy_score(s_true, s_pred)

    print("\n" + "="*100)
    print(f"📦 {run_dir} | arch={arch} | ckpt={ckpt_name} | img={img_size} | windows={len(win_df)} | subjects={len(subj_df)}")
    print(f"WINDOW: acc={w_acc:.4f} | macroF1={w_f1:.4f}")
    print(f"SUBJECT: acc={s_acc:.4f} | macroF1={s_f1:.4f} | balAcc={s_bal:.4f}")
    print(classification_report(s_true, s_pred, target_names=[idx2label[i] for i in range(len(idx2label))],
                                 digits=4, zero_division=0))
    print("="*100)

    if save_subject_csv:
        out_csv = run_dir / f"subject_preds_{split}_{agg}.csv"
        subj_df.to_csv(out_csv, index=False)
        print(f"💾 saved subject-level predictions -> {out_csv}")

    return {
        "run_dir": str(run_dir),
        "arch": arch,
        "ckpt": ckpt_name,
        "split": split,
        "subjects": int(len(subj_df)),
        "agg": agg,
        "conf_thresh": conf_thresh,
        "trim_frac": trim_frac,
        "min_win": min_win,
        "tau2": tau2 if tau2 is not None else "",
        "tta": ",".join(map(str, tta_scales)) if tta_scales else "",
        "Window Accuracy": w_acc,
        "Window Macro F1": w_f1,
        "Subject Accuracy": s_acc,
        "Subject Macro F1": s_f1,
        "Subject Balanced Acc": s_bal
    }

# ---------- Main ----------
def main():
    ap = argparse.ArgumentParser("Evaluate ALL model runs (LightCNN + torchvision/timm) with subject-level aggregation")
    ap.add_argument("--root", type=str, required=True, help="Project root containing run folders")
    ap.add_argument("--split", type=str, default="test", choices=["val","test"])
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--batch_size", type=int, default=32, help="Eval batch size (doesn't change model accuracy)")
    ap.add_argument("--num_workers", type=int, default=2)

    # Aggregation options
    ap.add_argument("--agg", type=str, default="trim_entropy", choices=["mean","max","vote","trim","trim_entropy"])
    ap.add_argument("--conf_thresh", type=float, default=0.0, help="Drop low-confidence windows (< this)")
    ap.add_argument("--trim_frac", type=float, default=0.2, help="Trim fraction for trim/trim_entropy")
    ap.add_argument("--min_win", type=int, default=6, help="Min windows per subject after filtering")
    ap.add_argument("--tau2", type=float, default=None, help="Optional class-2 subject threshold (force class-2 if mean prob2>tau2)")

    # TTA
    ap.add_argument("--tta_scales", type=str, default=None, help="e.g. '200,224,256' (applies to all runs)")

    ap.add_argument("--save_subject_csv", action="store_true", help="Write per-run subject-level CSVs")
    ap.add_argument("--summary_name", type=str, default=None, help="Custom name for summary CSV")
    args = ap.parse_args()

    set_seed()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    root = Path(args.root)

    runs = find_runs(root)
    if not runs:
        print(f"❌ no valid run folders found under: {root}")
        return
    print(f"✅ found {len(runs)} runs to evaluate.")

    tta_scales = [int(x) for x in args.tta_scales.split(",")] if args.tta_scales else []

    rows = []
    for rd in sorted(runs):
        row = evaluate_one_run(
            rd, args.split, device, args.batch_size, args.num_workers,
            args.agg, args.conf_thresh, args.trim_frac, args.min_win, args.tau2,
            tta_scales, args.save_subject_csv
        )
        if row: rows.append(row)

    if rows:
        df = pd.DataFrame(rows).sort_values(by=["Subject Macro F1","Subject Accuracy"], ascending=False).reset_index(drop=True)
        print("\n" + "#"*28 + " FINAL SUMMARY " + "#"*28)
        print(df.to_string(index=False))

        out_name = args.summary_name or f"all_models_subject_eval_{args.split}_{args.agg}.csv"
        out = root / out_name
        df.to_csv(out, index=False)
        print(f"\n💾 summary saved to: {out}")

if __name__ == "__main__":
    main()