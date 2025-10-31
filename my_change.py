# my_change.py
# LightCNN (DSConv) baseline + post-hoc rare-class logit calibration
# - Train: CrossEntropy with inverse-frequency class weights
# - Batching: subject-mix sampler (no balanced sampling)
# - Augs: mild, KxF-safe
# - Cosine LR + warmup, AMP, grad clipping, BN/bias no-decay
# - Early stop on val macro-F1 (tie-break on lower val loss)
# - After training: search a single bias Delta for the rare class on VAL to maximize macro-F1,
#   with guardrails: recall drop for classes 0 & 1 <= 0.02 (2 percentage points).
#   Apply that Delta at TEST time.

import os, json, math, time, random, shutil
from types import SimpleNamespace
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, BatchSampler
from torchvision import transforms
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix

# ========= EDIT THESE DEFAULTS =========
DEFAULT_MANIFEST = "/home/user/siraj/Project (2)-001/Project/features/images_rgb/manifest_224_balanced_smote.csv"
DEFAULT_OUTDIR   = "/home/user/siraj/Project (2)-001/Project/runs_lightcnn_calib"

DEFAULT_TRAINING = dict(
    epochs=100, warmup_epochs=5, bs=32, seed=1337,
    lr=3e-4, weight_decay=1e-4, dropout=0.35, width=32, img_size=224, num_workers=4,
    patience=9, f1_eps=0.002
)

CALIB = dict(
    enable=True,
    protect_classes=(0,1),      # do not let their recall drop > tol
    recall_drop_tol=0.02,      # 2 percentage points
    delta_min=-1.5,             # search range for bias Delta on rare class
    delta_max= 1.5,
    delta_step=0.1
)
# ======================================

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD   = [0.229, 0.224, 0.225]
GRAD_CLIP_NORM = 1.0

def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

# ---------- Dataset ----------
class ManifestImageDataset(Dataset):
    """
    CSV must have: image_path, subject, label, split in {train,val,test}
    Returns (img, label, subject, idx_in_split)
    """
    def __init__(self, manifest_csv, split, label2idx=None, tfm=None):
        df = pd.read_csv(manifest_csv)
        df = df[df["split"].str.lower()==split.lower()].reset_index(drop=True)
        if label2idx is None:
            classes = sorted(df["label"].unique().tolist())
            self.label2idx = {str(c): i for i, c in enumerate(classes)}
        else:
            self.label2idx = label2idx
        self.items = []
        for i, r in df.iterrows():
            self.items.append({
                "path": str(r["image_path"]),
                "label": self.label2idx[str(r["label"])],
                "subject": str(r["subject"]),
                "idx": i
            })
        self.tfm = tfm

    def __len__(self): return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        img = Image.open(it["path"]).convert("RGB")
        if self.tfm: img = self.tfm(img)
        return img, it["label"], it["subject"], i

class SubjectMixBatchSampler(BatchSampler):
    """Keeps batches mixed across subjects (simple & cheap)."""
    def __init__(self, dataset: ManifestImageDataset, batch_size: int, drop_last: bool=True):
        self.batch_size = batch_size; self.drop_last = drop_last
        groups = defaultdict(list)
        for idx, it in enumerate(dataset.items):
            groups[it["subject"]].append(idx)
        self.groups = {s: random.sample(ixs, k=len(ixs)) for s, ixs in groups.items()}
        self.subjects = list(self.groups.keys())

    def __iter__(self):
        local = {s: ixs[:] for s, ixs in self.groups.items()}
        active = [s for s in self.subjects if len(local[s])>0]
        random.shuffle(active)
        batch = []
        while len(active)>0:
            for s in list(active):
                if len(local[s])==0:
                    active.remove(s); continue
                batch.append(local[s].pop())
                if len(batch)==self.batch_size:
                    yield batch; batch=[]
            random.shuffle(active)
        if (not self.drop_last) and len(batch)>0:
            yield batch

    def __len__(self):
        total = sum(len(ixs) for ixs in self.groups.values())
        return total // self.batch_size if self.drop_last else ((total + self.batch_size - 1)//self.batch_size)

# ---------- Model ----------
class DSConvBlock(nn.Module):
    """Depthwise-Separable Conv: DW 3x3 + PW 1x1 -> BN -> ReLU."""
    def __init__(self, in_ch, out_ch, stride=1, dilation=1):
        super().__init__()
        padding = dilation
        self.dw = nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride,
                             padding=padding, dilation=dilation,
                             groups=in_ch, bias=False)
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)
    def forward(self, x):
        x = self.dw(x); x = self.pw(x); x = self.bn(x); x = self.act(x)
        return x

class LightCNN(nn.Module):
    """stem -> 4 stages (2 DS blocks each) -> GAP -> Dropout -> Linear"""
    def __init__(self, num_classes: int = 3, in_chans: int = 3, width: int = 32, dropout: float = 0.3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_chans, width, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
        )
        self.stage1 = nn.Sequential(DSConvBlock(width,   width,   stride=1),
                                     DSConvBlock(width,   width*2, stride=2))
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
        x = self.head(x)
        return x

# ---------- Utils ----------
def add_weight_decay_excluding_bn_bias(model, base_wd, base_lr):
    """Apply weight decay to all params except BN/bias."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.endswith(".bias") or ("bn" in name.lower()) or ("batchnorm" in name.lower()):
            no_decay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay, "weight_decay": base_wd, "lr": base_lr},
        {"params": no_decay, "weight_decay": 0.0,   "lr": base_lr},
    ]

def inv_freq_class_weights_from_dataset(ds, n_classes: int):
    """Inverse-frequency weights normalized to mean 1.0."""
    counts = np.zeros(n_classes, dtype=np.float64)
    for _, y, _, _ in ds:
        counts[y] += 1
    counts[counts == 0] = 1.0
    inv = 1.0 / counts
    w = inv * (n_classes / inv.sum())
    return torch.tensor(w, dtype=torch.float32), counts

def cosine_with_warmup_lambda(total_steps, warmup_steps):
    def fn(step):
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    return fn

def per_class_recalls(y_true, y_pred, n_classes):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
    with np.errstate(divide='ignore', invalid='ignore'):
        recalls = np.diag(cm) / np.maximum(1, cm.sum(axis=1))
        recalls = np.nan_to_num(recalls, nan=0.0)
    return recalls

@torch.no_grad()
def eval_epoch(model, loader, device, logit_bias: torch.Tensor | None = None):
    """Return aggregated metrics; optional logit_bias added before argmax."""
    model.eval()
    ce = nn.CrossEntropyLoss(reduction="sum")
    total, n = 0.0, 0
    y_true, y_pred = [], []
    for xb, yb, _, _ in loader:
        xb = xb.to(device, non_blocking=True); yb = yb.to(device, non_blocking=True)
        logits = model(xb)
        total += ce(logits, yb).item(); n += yb.size(0)
        if logit_bias is not None:
            logits = logits + logit_bias.to(logits.device, dtype=logits.dtype)
        y_true.append(yb.cpu().numpy()); y_pred.append(logits.argmax(1).cpu().numpy())
    y_true = np.concatenate(y_true); y_pred = np.concatenate(y_pred)
    loss = total/n if n>0 else 0.0
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    acc = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, digits=4, zero_division=0)
    recalls = per_class_recalls(y_true, y_pred, len(np.unique(y_true)))
    return loss, macro_f1, acc, report, y_true, y_pred, recalls

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# ---------- Calibration (rare-class logit bias search) ----------
@torch.no_grad()
def find_best_rare_class_bias(model, loader, device, n_classes, rare_class, protect_classes, recall_drop_tol, delta_min, delta_max, delta_step):
    """Grid-search Delta for rare_class logit on VAL to maximize macro-F1 with recall guards."""
    # Baseline (no bias)
    _, base_f1, _, _, _, _, base_recalls = eval_epoch(model, loader, device, logit_bias=None)

    best_delta, best_f1 = 0.0, base_f1
    deltas = np.arange(delta_min, delta_max + 1e-9, delta_step)
    for d in deltas:
        bias = torch.zeros(n_classes)
        bias[rare_class] = float(d)
        _, f1, _, _, _, _, recalls = eval_epoch(model, loader, device, logit_bias=bias)
        guard_ok = True
        for c in protect_classes:
            if recalls[c] < base_recalls[c] - recall_drop_tol:
                guard_ok = False
                break
        if guard_ok and f1 > best_f1 + 1e-6:
            best_f1, best_delta = f1, float(d)
    # Return best (Delta, improved_f1, baseline_f1, baseline_recalls)
    return best_delta, best_f1, base_f1, base_recalls

# ---------- Main ----------
def main():
    args = SimpleNamespace(
        manifest=DEFAULT_MANIFEST,
        outdir=DEFAULT_OUTDIR,
        **DEFAULT_TRAINING
    )
    calib = SimpleNamespace(**CALIB)
    set_seed(args.seed)

    # Outdir
    stamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.outdir) / f"lightcnn_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.manifest, run_dir/"manifest_used.csv")

    with open(run_dir/"hyperparams.json", "w") as f:
        json.dump({
            "epochs": args.epochs, "warmup_epochs": args.warmup_epochs,
            "bs": args.bs, "seed": args.seed, "lr": args.lr, "weight_decay": args.weight_decay,
            "dropout": args.dropout, "width": args.width, "img_size": args.img_size,
            "patience": args.patience
        }, f, indent=2)

    # Device
    use_amp = torch.cuda.is_available()
    device = torch.device("cuda" if use_amp else "cpu")
    print("Device:", device)
    if use_amp: print("GPU:", torch.cuda.get_device_name(0))

    # Transforms (mild; KxF-safe)
    tfm_train = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ColorJitter(brightness=0.08, contrast=0.08, saturation=0.04),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    tfm_eval = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    # Data
    train_ds = ManifestImageDataset(args.manifest, split="train", tfm=tfm_train)
    val_ds   = ManifestImageDataset(args.manifest, split="val",   label2idx=train_ds.label2idx, tfm=tfm_eval)
    try:
        test_ds = ManifestImageDataset(args.manifest, split="test", label2idx=train_ds.label2idx, tfm=tfm_eval)
        has_test = len(test_ds) > 0
    except Exception:
        test_ds = None; has_test = False

    with open(run_dir/"label2idx.json", "w") as f:
        json.dump(train_ds.label2idx, f, indent=2)

    n_classes = len(train_ds.label2idx)

    # Class weights (inverse frequency) + identify rarest class
    ce_weights, train_counts = inv_freq_class_weights_from_dataset(train_ds, n_classes)
    rare_class = int(np.argmin(train_counts))
    ce_weights = ce_weights.to(device)

    # Loaders (subject-mix)
    train_sampler = SubjectMixBatchSampler(train_ds, batch_size=args.bs, drop_last=True)
    train_loader  = DataLoader(train_ds, batch_sampler=train_sampler, num_workers=args.num_workers, pin_memory=True)
    val_loader    = DataLoader(val_ds, batch_size=args.bs, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    test_loader   = DataLoader(test_ds, batch_size=args.bs, shuffle=False, num_workers=args.num_workers, pin_memory=True) if has_test else None

    # Model
    model = LightCNN(num_classes=n_classes, in_chans=3, width=args.width, dropout=args.dropout).to(device)
    print(f"Trainable params: {count_params(model)/1e6:.3f} M")

    # Optimizer (BN/bias no-decay)
    param_groups = add_weight_decay_excluding_bn_bias(model, base_wd=args.weight_decay, base_lr=args.lr)
    optimizer = torch.optim.AdamW(param_groups)

    # Scheduler + AMP
    total_steps  = max(1, args.epochs) * max(1, len(train_loader))
    warmup_steps = args.warmup_epochs * max(1, len(train_loader))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=cosine_with_warmup_lambda(total_steps, warmup_steps)
    )
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    # Criterion
    criterion = nn.CrossEntropyLoss(weight=ce_weights)

    # Early-stopping / tracking
    best_macro_f1, best_epoch = -1.0, -1
    best_loss = float("inf")
    patience, max_patience = args.patience, args.patience
    history = []

    # ---------- Train ----------
    for epoch in range(1, args.epochs + 1):
        model.train()
        running, n_seen = 0.0, 0

        for xb, yb, _, _ in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=use_amp):
                logits = model(xb)
                loss = criterion(logits, yb)

            # AMP + grad clipping (unscale then clip)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            scaler.step(optimizer); scaler.update()
            scheduler.step()

            running += loss.item() * xb.size(0); n_seen += xb.size(0)

        # ===== Validation =====
        val_loss, val_f1, val_acc, val_report, _, _, _ = eval_epoch(model, val_loader, device, logit_bias=None)
        print(f"Epoch {epoch:03d} | train_loss={running/max(1,n_seen):.4f} | val_loss={val_loss:.4f} | val_macroF1={val_f1:.4f} | val_acc={val_acc:.4f}")

        # --- acceptance logic (simple) ---
        improve_f1 = (val_f1 > best_macro_f1 + 1e-6)
        tie_f1 = abs(val_f1 - best_macro_f1) <= args.f1_eps
        better_loss = val_loss < best_loss - 1e-3

        accept = improve_f1 or (tie_f1 and better_loss)
        if accept:
            best_macro_f1, best_epoch, patience = val_f1, epoch, max_patience
            best_loss = min(best_loss, val_loss)
            torch.save({
                "model": model.state_dict(),
                "epoch": epoch,
                "best_f1": float(best_macro_f1),
                "label2idx": train_ds.label2idx
            }, run_dir/"best.ckpt")
            with open(run_dir/"val_report.txt", "w") as f: f.write(val_report)
        else:
            patience -= 1
            if patience == 0:
                print(f"Early stopping at epoch {epoch} (best @ {best_epoch}, F1={best_macro_f1:.4f})")
                break

        history.append({
            "epoch": epoch,
            "train_loss": running/max(1,n_seen),
            "val_loss": val_loss,
            "val_macroF1": val_f1,
            "val_acc": val_acc
        })

    # ===== Final eval with best weights (no calibration) =====
    ckpt = torch.load(run_dir/"best.ckpt", map_location="cpu")
    model.load_state_dict(ckpt["model"], strict=True)

    val_loss, val_f1, val_acc, val_report, y_true_v, y_pred_v, rec_v = eval_epoch(model, val_loader, device, logit_bias=None)
    print("\n[Best model] VAL macro-F1 (no calib):", f"{val_f1:.4f}", "| best_epoch:", ckpt.get("epoch", -1))
    with open(run_dir/"val_report.txt", "w") as f: f.write(val_report)

    test_raw = {}
    if test_loader is not None:
        t_loss, t_f1, t_acc, t_report, y_true_t, y_pred_t, rec_t = eval_epoch(model, test_loader, device, logit_bias=None)
        test_raw = {"loss": float(t_loss), "macro_f1": float(t_f1), "acc": float(t_acc), "recalls": rec_t.tolist()}
        print("[Best model] TEST macro-F1 (no calib):", f"{t_f1:.4f}", "| acc=", f"{t_acc:.4f}")
        with open(run_dir/"test_report.txt", "w") as f: f.write(t_report)

    # ===== Optional: rare-class calibration on VAL, apply to TEST =====
    calib = SimpleNamespace(**CALIB)
    best_delta = 0.0
    calib_val = {}
    calib_test = {}
    if calib.enable:
        best_delta, f1_cal, f1_base, base_rec = find_best_rare_class_bias(
            model, val_loader, device, n_classes=n_classes, rare_class=int(np.argmin(train_counts)),
            protect_classes=calib.protect_classes, recall_drop_tol=calib.recall_drop_tol,
            delta_min=calib.delta_min, delta_max=calib.delta_max, delta_step=calib.delta_step
        )
        bias_vec = torch.zeros(n_classes); bias_vec[int(np.argmin(train_counts))] = best_delta
        # calibrated VAL metrics
        v2_loss, v2_f1, v2_acc, v2_report, _, _, v2_rec = eval_epoch(model, val_loader, device, logit_bias=bias_vec)
        calib_val = {
            "delta": float(best_delta),
            "macro_f1": float(v2_f1),
            "acc": float(v2_acc),
            "recalls": v2_rec.tolist()
        }
        with open(run_dir/"val_report_calibrated.txt", "w") as f: f.write(v2_report)
        print(f"\n[Calib] VAL macro-F1 (Delta={best_delta:+.2f} on rare class): {v2_f1:.4f} (base {f1_base:.4f})")

        if test_loader is not None:
            tl2, tf2, ta2, tr2, _, _, _ = eval_epoch(model, test_loader, device, logit_bias=bias_vec)
            calib_test = {"loss": float(tl2), "macro_f1": float(tf2), "acc": float(ta2)}
            with open(run_dir/"test_report_calibrated.txt", "w") as f: f.write(tr2)
            print("[Calib] TEST macro-F1:", f"{tf2:.4f}", "| acc=", f"{ta2:.4f}")

    # ===== Save summary =====
    results = {
        "arch": "LightCNN(DSConv)",
        "best_val_macro_f1_no_calib": float(val_f1),
        "best_epoch": int(ckpt.get("epoch", -1)),
        "params_M": round(count_params(model)/1e6, 3),
        "manifest": str(Path(args.manifest).resolve()),
        "img_size": args.img_size,
        **DEFAULT_TRAINING,
        "history": history,
        "train_counts": [int(x) for x in train_counts],
        "rare_class": int(np.argmin(train_counts)),
        "val_no_calib_recalls": rec_v.tolist(),
        "test_no_calib": test_raw,
        "calibration": {
            "enabled": calib.enable,
            "protect_classes": calib.protect_classes,
            "recall_drop_tol": calib.recall_drop_tol,
            "search_range": [calib.delta_min, calib.delta_max, calib.delta_step],
            "best_delta": float(best_delta),
            "val_calibrated": calib_val,
            "test_calibrated": calib_test
        }
    }
    with open(run_dir/"training_summary.json", "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()