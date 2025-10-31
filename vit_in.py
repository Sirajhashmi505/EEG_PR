# src/09d_train_vit_s16_224.py
import os
import json
import math
import time
import argparse
import random
import shutil
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, BatchSampler
from torchvision import transforms
from sklearn.metrics import f1_score, accuracy_score, classification_report

# ----- timm (ViT + MixUp/CutMix) -----
try:
    import timm
    from timm.data import Mixup
except Exception as e:
    raise SystemExit("This script requires 'timm'. Install with: pip install timm") from e

# ===================== DEFAULT PATHS (224 px) =====================
DEFAULT_MANIFEST = "/home/user/siraj/Project (2)-001/Project/features/images_rgb/manifest_224_balanced_smote.csv"
DEFAULT_OUTDIR   = "/home/user/siraj/Project (2)-001/Project/vit_with_bal_0.02_bs32"
# =================================================================

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# ---------------- Dataset & Sampler ----------------
class ManifestImageDataset(Dataset):
    """
    Manifest CSV columns required:
      image_path, subject, label, split ∈ {train,val,test}
    """
    def __init__(self, manifest_csv, split, label2idx=None, tfm=None):
        df = pd.read_csv(manifest_csv)
        df = df[df["split"].str.lower() == split.lower()].reset_index(drop=True)
        if label2idx is None:
            classes = sorted(df["label"].unique().tolist())
            self.label2idx = {c: i for i, c in enumerate(classes)}
        else:
            self.label2idx = label2idx
        self.items = [
            {"path": str(r["image_path"]),
             "label": self.label2idx[str(r["label"])],
             "subject": str(r["subject"])}
            for _, r in df.iterrows()
        ]
        self.tfm = tfm

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        img = Image.open(it["path"]).convert("RGB")  # 3-ch by default
        if self.tfm:
            img = self.tfm(img)
        return img, it["label"], it["subject"]

class SubjectMixBatchSampler(BatchSampler):
    """Ensure each batch mixes subjects (and yields full batches)."""
    def __init__(self, dataset: ManifestImageDataset, batch_size: int, drop_last: bool = True):
        self.batch_size = batch_size
        self.drop_last = drop_last
        groups = defaultdict(list)
        for idx, it in enumerate(dataset.items):
            groups[it["subject"]].append(idx)
        self.groups = {s: random.sample(ixs, k=len(ixs)) for s, ixs in groups.items()}
        self.subjects = list(self.groups.keys())

    def __iter__(self):
        local = {s: ixs[:] for s, ixs in self.groups.items()}
        active = [s for s in self.subjects if len(local[s]) > 0]
        random.shuffle(active)
        batch = []
        while len(active) > 0:
            for s in list(active):
                if len(local[s]) == 0:
                    active.remove(s)
                    continue
                batch.append(local[s].pop())
                if len(batch) == self.batch_size:
                    yield batch
                    batch = []
            random.shuffle(active)
        if (not self.drop_last) and len(batch) > 0:
            yield batch

    def __len__(self):
        total = sum(len(ixs) for ixs in self.groups.values())
        if self.drop_last:
            return total // self.batch_size
        else:
            return (total + self.batch_size - 1) // self.batch_size

# ---------------- Model & Loss ----------------
def build_vit_s16(num_classes: int,
                  in_chans: int = 3,
                  drop_path: float = 0.10,
                  pretrained: bool = False,
                  local_ckpt: str = ""):
    """
    ViT Small / Patch16 / 224.
    Option A default: pretrained=False (no internet needed).
    If local_ckpt is provided, loads it; otherwise uses random init.
    If pretrained=True and no local_ckpt, will TRY to download; if blocked, falls back safely.
    """
    # Create base model
    model = timm.create_model(
        'vit_small_patch16_224',
        pretrained=False,                     # we will control loading below
        num_classes=num_classes,
        in_chans=in_chans,
        drop_path_rate=drop_path
    )

    # Prefer local checkpoint if given
    if local_ckpt and os.path.exists(local_ckpt):
        sd = torch.load(local_ckpt, map_location="cpu")
        if isinstance(sd, dict) and "model" in sd:
            sd = sd["model"]
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"[INFO] Loaded local checkpoint: missing={len(missing)}, unexpected={len(unexpected)}")
        return model

    # If user asked for pretrained and there is internet, try; if it fails, fallback silently.
    if pretrained:
        try:
            model_pre = timm.create_model(
                'vit_small_patch16_224',
                pretrained=True,
                num_classes=num_classes,
                in_chans=in_chans,
                drop_path_rate=drop_path
            )
            return model_pre
        except Exception as e:
            print("[WARN] Could not load pretrained weights (network?). Falling back to random init.")
            # keep randomly initialized 'model'

    return model

class WeightedSoftTargetCrossEntropy(nn.Module):
    """
    CE for soft labels (MixUp/CutMix) with per-class weights w_c (∝ 1/freq).
    target: [B, C] soft
    logits: [B, C]
    """
    def __init__(self, class_weights: torch.Tensor):
        super().__init__()
        w = class_weights.clone().detach().float()
        # normalize so mean weight ≈ 1
        self.register_buffer("w", w * (w.numel() / (w.sum() + 1e-12)))

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logp = torch.log_softmax(logits, dim=-1)
        return -(target * logp * self.w).sum(dim=-1).mean()

def compute_class_weights(ds: ManifestImageDataset, n_classes: int) -> torch.Tensor:
    counts = np.zeros(n_classes, dtype=np.float64)
    for _, y, _ in ds:
        counts[y] += 1
    counts[counts == 0] = 1.0
    inv = 1.0 / counts
    w = inv * (n_classes / inv.sum())
    return torch.tensor(w, dtype=torch.float32)

def cosine_with_warmup_lambda(total_steps, warmup_steps):
    def fn(step):
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    return fn

@torch.no_grad()
def eval_epoch(model, loader, device):
    model.eval()
    ce = nn.CrossEntropyLoss(reduction="sum")
    total, n = 0.0, 0
    y_true, y_pred = [], []
    for xb, yb, _ in loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        logits = model(xb)
        total += ce(logits, yb).item()
        n += yb.size(0)
        y_true.append(yb.cpu().numpy())
        y_pred.append(logits.argmax(1).cpu().numpy())
    y_true = np.concatenate(y_true)
    y_pred = np.concatenate(y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    acc = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, digits=4)
    return total / n, macro_f1, acc, report

# ---------------- Train ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest",      type=str, default=DEFAULT_MANIFEST)
    ap.add_argument("--outdir",        type=str, default=DEFAULT_OUTDIR)
    ap.add_argument("--epochs",        type=int, default=100)
    ap.add_argument("--warmup_epochs", type=int, default=10)
    ap.add_argument("--bs",            type=int, default=32, help="Batch size. MUST be an even number (MixUp).")
    ap.add_argument("--seed",          type=int, default=1337)
    ap.add_argument("--lr",            type=float, default=5e-4)
    ap.add_argument("--wd",            type=float, default=0.05)
    ap.add_argument("--drop_path",     type=float, default=0.10)
    ap.add_argument("--mixup_alpha",   type=float, default=0.20)
    ap.add_argument("--cutmix_alpha",  type=float, default=1.00)
    ap.add_argument("--mix_prob",      type=float, default=1.00)
    ap.add_argument("--switch_prob",   type=float, default=0.50)
    ap.add_argument("--labelsmooth",   type=float, default=0.10)
    ap.add_argument("--patience",      type=int, default=10)
    ap.add_argument("--num_workers",   type=int, default=4)
    ap.add_argument("--in_chans",      type=int, default=3, help="Input channels (3 for RGB, 1 for grayscale)")

    # Option A controls:
    ap.add_argument("--pretrained",    type=int, default=0, help="0 = random init (no download), 1 = try pretrained")
    ap.add_argument("--local_ckpt",    type=str, default="", help="Optional local .pth/.pt/.safetensors to load instead of downloading")

    args = ap.parse_args()
    assert args.bs % 2 == 0, "Use an EVEN --bs with MixUp/CutMix (e.g., 64 or 128)."

    set_seed(args.seed)

    # Run dir
    stamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.outdir) / f"vit_s16_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.manifest, run_dir / "manifest_used.csv")

    with open(run_dir / "hyperparams.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    use_amp = torch.cuda.is_available()
    device = torch.device("cuda" if use_amp else "cpu")
    print("Device:", device)
    if use_amp:
        print("GPU:", torch.cuda.get_device_name(0))

    # ----------- 224x224 transforms (ViT-S/16 expects 224) -----------
    tfm = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    # Data
    train_ds = ManifestImageDataset(args.manifest, split="train", tfm=tfm)
    val_ds   = ManifestImageDataset(args.manifest, split="val",   label2idx=train_ds.label2idx, tfm=tfm)
    try:
        test_ds = ManifestImageDataset(args.manifest, split="test", label2idx=train_ds.label2idx, tfm=tfm)
        has_test = len(test_ds) > 0
    except Exception:
        test_ds = None
        has_test = False

    with open(run_dir / "label2idx.json", "w") as f:
        json.dump(train_ds.label2idx, f, indent=2)

    n_classes = len(train_ds.label2idx)
    class_weights = compute_class_weights(train_ds, n_classes).to(device)

    train_sampler = SubjectMixBatchSampler(train_ds, batch_size=args.bs, drop_last=True)
    train_loader  = DataLoader(train_ds, batch_sampler=train_sampler, num_workers=args.num_workers, pin_memory=True)
    val_loader    = DataLoader(val_ds, batch_size=args.bs, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    test_loader   = DataLoader(test_ds, batch_size=args.bs, shuffle=False, num_workers=args.num_workers, pin_memory=True) if has_test else None

    print(f"Train samples: {len(train_ds)} | Batches/epoch: {len(train_loader)}")
    print(f"Val samples:   {len(val_ds)}")

    # Model (Option A: default pretrained=False, no downloads)
    model = build_vit_s16(
        n_classes,
        in_chans=args.in_chans,
        drop_path=args.drop_path,
        pretrained=bool(args.pretrained),
        local_ckpt=args.local_ckpt
    ).to(device)

    # MixUp/CutMix (timm handles one-hot + smoothing + mixing)
    mixup_fn = Mixup(
        mixup_alpha=args.mixup_alpha,
        cutmix_alpha=args.cutmix_alpha,
        prob=args.mix_prob,
        switch_prob=args.switch_prob,
        mode='batch',
        label_smoothing=args.labelsmooth,
        num_classes=n_classes
    )
    # Soft-label loss with class weights
    criterion = WeightedSoftTargetCrossEntropy(class_weights)

    # Optim / Sched (cosine with warmup by epochs)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    total_steps  = args.epochs * max(1, len(train_loader))
    warmup_steps = args.warmup_epochs * max(1, len(train_loader))
    lr_lambda = cosine_with_warmup_lambda(total_steps, warmup_steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    best_f1, best_epoch, patience = -1.0, -1, args.patience
    for epoch in range(1, args.epochs + 1):
        model.train()
        running, n_seen = 0.0, 0

        for xb, yb, _ in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            # timm Mixup: returns soft targets [B, C]
            xb, yb_soft = mixup_fn(xb, yb)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=use_amp):
                logits = model(xb)
                loss = criterion(logits, yb_soft)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running += loss.item() * xb.size(0)
            n_seen += xb.size(0)

        # ---- Validation (hard labels, no mixup) ----
        val_loss, val_f1, val_acc, val_report = eval_epoch(model, val_loader, device)
        print(f"Epoch {epoch:03d} | train_loss={running/n_seen:.4f} | val_loss={val_loss:.4f} | val_macroF1={val_f1:.4f} | val_acc={val_acc:.4f}")

        # early stopping on val macro-F1
        if val_f1 > best_f1:
            best_f1, best_epoch, patience = val_f1, epoch, args.patience
            torch.save({
                "model": model.state_dict(),
                "epoch": epoch,
                "best_f1": best_f1,
                "label2idx": train_ds.label2idx
            }, run_dir / "best.ckpt")
            with open(run_dir / "val_report.txt", "w") as f:
                f.write(val_report)
        else:
            patience -= 1
            if patience == 0:
                print(f"Early stopping at epoch {epoch} (best @ {best_epoch}, F1={best_f1:.4f})")
                break

    # Reload best & final val
    ckpt = torch.load(run_dir / "best.ckpt", map_location="cpu")
    model.load_state_dict(ckpt["model"])
    val_loss, val_f1, val_acc, val_report = eval_epoch(model, val_loader, device)
    print(f"\n[Best model] VAL macro-F1: {val_f1:.4f}")
    with open(run_dir / "val_report.txt", "w") as f:
        f.write(val_report)

    # Optional test
    if test_loader is not None:
        test_loss, test_f1, test_acc, test_report = eval_epoch(model, test_loader, device)
        print(f"[Best model] TEST macro-F1: {test_f1:.4f} | acc= {test_acc:.4f}")
        with open(run_dir / "test_report.txt", "w") as f:
            f.write(test_report)

    with open(run_dir / "training_summary.json", "w") as f:
        json.dump({
            "arch": "vit_small_patch16_224",
            "best_val_macro_f1": best_f1,
            "best_epoch": best_epoch,
            **vars(args)
        }, f, indent=2)

if __name__ == "__main__":
    main()
