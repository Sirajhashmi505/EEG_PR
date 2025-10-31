# vit_train_sweep.py
import os
import json
import math
import time
import argparse
import random
import shutil
import itertools
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, BatchSampler
from torchvision import transforms
from sklearn.metrics import f1_score, accuracy_score, classification_report

# ---- timm (ViT + MixUp/CutMix) ----
try:
    import timm
    from timm.data import Mixup
except Exception as e:
    raise SystemExit("This script requires 'timm'. Install with: pip install timm") from e

# ===================== DEFAULT PATHS (224 px) =====================
DEFAULT_MANIFEST = "/home/user/siraj/Project (2)-001/Project/features/images_rgb/manifest_224_balanced_smote.csv"
DEFAULT_OUTDIR   = "/home/user/siraj/Project (2)-001/Project/vit_sweep_runs"
# =================================================================

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# --- Default sweep parameters (can be overridden by command-line args) ---
DEFAULT_SWEEP_LRS      = [5e-4, 1e-3]
DEFAULT_SWEEP_BATCHES  = [32, 64]
DEFAULT_SWEEP_DROPOUTS = [0.10, 0.20]
DEFAULT_SWEEP_WDS      = [0.05, 0.10]
DEFAULT_SWEEP_LSS      = [0.02, 0.05]

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def parse_float_list(s, default):
    if s is None or s.strip() == "":
        return list(default)
    return [float(x) for x in s.split(",")]

def parse_int_list(s, default):
    if s is None or s.strip() == "":
        return list(default)
    return [int(x) for x in s.split(",")]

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
        img = Image.open(it["path"]).convert("RGB")
        if self.tfm:
            img = self.tfm(img)
        return img, it["label"], it["subject"]

class SubjectMixBatchSampler(BatchSampler):
    """Ensure each batch mixes subjects."""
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
def build_vit_s16(num_classes: int, in_chans: int = 3, drop_path: float = 0.10):
    """
    ViT Small / Patch16 / 224 (ImageNet pretrain).
    """
    model = timm.create_model(
        'vit_small_patch16_224',
        pretrained=True,
        num_classes=num_classes,
        in_chans=in_chans,
        drop_path_rate=drop_path
    )
    return model

class WeightedSoftTargetCrossEntropy(nn.Module):
    """
    CE for soft labels (MixUp/CutMix) with per-class weights w_c (∝ 1/freq).
    """
    def __init__(self, class_weights: torch.Tensor):
        super().__init__()
        w = class_weights.clone().detach().float()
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

# ---------------- Single Run Function ----------------
def run_one(manifest, outdir, lr, bs, dropout, wd, labelsmooth, epochs, warmup_epochs, seed, num_workers,
            mixup_alpha, cutmix_alpha, mix_prob, switch_prob, patience, in_chans):

    set_seed(seed)
    use_amp = torch.cuda.is_available()
    device = torch.device("cuda" if use_amp else "cpu")

    # This creates a unique run directory name based ONLY on hyperparameters
    run_dir_base = Path(outdir) / f"vit_lr{lr}_bs{bs}_do{dropout}_wd{wd}_ls{labelsmooth}"
    run_dir_base.mkdir(parents=True, exist_ok=True)
    
    # Check if a completed run already exists in this directory
    if (run_dir_base / "training_summary.json").exists():
        print(f"[SKIP] Found completed run for LR={lr}, BS={bs}, DO={dropout}, WD={wd}, LS={labelsmooth}. Skipping.")
        with open(run_dir_base / "training_summary.json", "r") as f:
            summary = json.load(f)
        return summary
    
    # If a previous run failed, delete its directory before starting a new one
    if (run_dir_base / "error.json").exists():
        print(f"[RETRY] Found failed run. Deleting old directory and retrying...")
        shutil.rmtree(run_dir_base)
        run_dir_base.mkdir(parents=True, exist_ok=True)

    # Use a timestamped subdirectory for this specific run
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = run_dir_base / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(manifest, run_dir / "manifest_used.csv")

    with open(run_dir / "hyperparams.json", "w") as f:
        json.dump({
            "lr": lr, "bs": bs, "dropout": dropout, "wd": wd, "labelsmooth": labelsmooth,
            "epochs": epochs, "warmup_epochs": warmup_epochs, "seed": seed, "num_workers": num_workers,
            "mixup_alpha": mixup_alpha, "cutmix_alpha": cutmix_alpha,
            "mix_prob": mix_prob, "switch_prob": switch_prob,
            "patience": patience, "in_chans": in_chans
        }, f, indent=2)

    print(f"Device: {device}")
    if use_amp:
        print("GPU:", torch.cuda.get_device_name(0))

    tfm = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    train_ds = ManifestImageDataset(manifest, split="train", tfm=tfm)
    val_ds = ManifestImageDataset(manifest, split="val", label2idx=train_ds.label2idx, tfm=tfm)
    try:
        test_ds = ManifestImageDataset(manifest, split="test", label2idx=train_ds.label2idx, tfm=tfm)
        has_test = len(test_ds) > 0
    except Exception:
        test_ds = None
        has_test = False

    with open(run_dir / "label2idx.json", "w") as f:
        json.dump(train_ds.label2idx, f, indent=2)

    n_classes = len(train_ds.label2idx)
    class_weights = compute_class_weights(train_ds, n_classes).to(device)

    train_sampler = SubjectMixBatchSampler(train_ds, batch_size=bs, drop_last=True)
    train_loader = DataLoader(train_ds, batch_sampler=train_sampler, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False, num_workers=num_workers, pin_memory=True) if has_test else None

    print(f"Train samples: {len(train_ds)} | Batches/epoch: {len(train_loader)}")
    print(f"Val samples:   {len(val_ds)}")

    model = build_vit_s16(n_classes, in_chans=in_chans, drop_path=dropout).to(device)

    mixup_fn = Mixup(
        mixup_alpha=mixup_alpha,
        cutmix_alpha=cutmix_alpha,
        prob=mix_prob,
        switch_prob=switch_prob,
        mode='batch',
        label_smoothing=labelsmooth,
        num_classes=n_classes
    )
    criterion = WeightedSoftTargetCrossEntropy(class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    total_steps = epochs * max(1, len(train_loader))
    warmup_steps = warmup_epochs * max(1, len(train_loader))
    lr_lambda = cosine_with_warmup_lambda(total_steps, warmup_steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    best_f1, best_epoch, patience_counter = -1.0, -1, patience
    try:
        for epoch in range(1, epochs + 1):
            model.train()
            running, n_seen = 0.0, 0

            for xb, yb, _ in train_loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                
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

            val_loss, val_f1, val_acc, val_report = eval_epoch(model, val_loader, device)
            print(f"Epoch {epoch:03d} | train_loss={running/n_seen:.4f} | val_loss={val_loss:.4f} | val_macroF1={val_f1:.4f} | val_acc={val_acc:.4f}")

            if val_f1 > best_f1:
                best_f1, best_epoch, patience_counter = val_f1, epoch, patience
                torch.save({
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "best_f1": best_f1,
                    "label2idx": train_ds.label2idx
                }, run_dir / "best.ckpt")
                with open(run_dir / "val_report.txt", "w") as f:
                    f.write(val_report)
            else:
                patience_counter -= 1
                if patience_counter == 0:
                    print(f"Early stopping at epoch {epoch} (best @ {best_epoch}, F1={best_f1:.4f})")
                    break

        if best_f1 == -1.0:
            print("[WARN] No improvements observed. Returning default metrics.")
            return {
                "lr": lr, "bs": bs, "dropout": dropout, "wd": wd, "labelsmooth": labelsmooth,
                "best_val_macro_f1": -1.0,
                "best_epoch": -1,
                "val_acc": 0.0,
                "test_macro_f1": 0.0,
                "test_acc": 0.0,
                "status": "failed_to_converge"
            }
        
        # Load best model for final evaluation
        ckpt = torch.load(run_dir / "best.ckpt", map_location="cpu")
        model.load_state_dict(ckpt["model"])

        val_loss, val_f1, val_acc, val_report = eval_epoch(model, val_loader, device)
        print(f"\n[Best model] VAL macro-F1: {val_f1:.4f}")
        with open(run_dir / "final_val_report.txt", "w") as f:
            f.write(val_report)

        test_f1, test_acc = 0.0, 0.0
        if test_loader is not None:
            test_loss, test_f1, test_acc, test_report = eval_epoch(model, test_loader, device)
            print(f"[Best model] TEST macro-F1: {test_f1:.4f} | acc= {test_acc:.4f}")
            with open(run_dir / "test_report.txt", "w") as f:
                f.write(test_report)

        summary = {
            "arch": "vit_small_patch16_224",
            "lr": lr, "bs": bs, "dropout": dropout, "wd": wd, "labelsmooth": labelsmooth,
            "best_val_macro_f1": best_f1,
            "best_epoch": best_epoch,
            "final_val_macro_f1": val_f1,
            "val_acc": val_acc,
            "test_macro_f1": test_f1,
            "test_acc": test_acc,
            "status": "success",
            "run_dir": str(run_dir)
        }
        with open(run_dir_base / "training_summary.json", "w") as f:
            json.dump(summary, f, indent=2)

        return summary
    
    except RuntimeError as e:
        msg = str(e)
        print(f"[ERROR] Run failed due to: {msg}")
        # Save error message to prevent re-running this config
        with open(run_dir_base / "error.json", "w") as f:
            json.dump({"error_msg": msg, "timestamp": timestamp}, f, indent=2)
        return {
            "lr": lr, "bs": bs, "dropout": dropout, "wd": wd, "labelsmooth": labelsmooth,
            "status": "error",
            "error_msg": msg,
            "run_dir": str(run_dir)
        }


# ---------------- Main Sweep Function ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=str, default=DEFAULT_MANIFEST)
    ap.add_argument("--outdir", type=str, default=DEFAULT_OUTDIR)
    
    # --- Sweep-able parameters ---
    ap.add_argument("--lrs", type=str, default="", help="Comma-separated list of LRs, e.g., '5e-4,1e-3'")
    ap.add_argument("--bss", type=str, default="", help="Comma-separated list of batch sizes, e.g., '32,64'")
    ap.add_argument("--dropouts", type=str, default="", help="Comma-separated list of dropouts, e.g., '0.1,0.2'")
    ap.add_argument("--wds", type=str, default="", help="Comma-separated list of weight decays, e.g., '0.05,0.1'")
    ap.add_argument("--labelsmooths", type=str, default="", help="Comma-separated list of label smoothing values, e.g., '0.02,0.05'")

    # --- Fixed training parameters ---
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--warmup_epochs", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--mixup_alpha", type=float, default=0.20)
    ap.add_argument("--cutmix_alpha", type=float, default=1.00)
    ap.add_argument("--mix_prob", type=float, default=1.00)
    ap.add_argument("--switch_prob", type=float, default=0.50)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--in_chans", type=int, default=3)
    
    args = ap.parse_args()

    # Use defaults if no lists are provided
    lr_list = parse_float_list(args.lrs, DEFAULT_SWEEP_LRS)
    bs_list = parse_int_list(args.bss, DEFAULT_SWEEP_BATCHES)
    do_list = parse_float_list(args.dropouts, DEFAULT_SWEEP_DROPOUTS)
    wd_list = parse_float_list(args.wds, DEFAULT_SWEEP_WDS)
    ls_list = parse_float_list(args.labelsmooths, DEFAULT_SWEEP_LSS)

    Path(args.outdir).mkdir(parents=True, exist_ok=True)
    
    summary_results = []
    
    # Generate all combinations and run them
    for lr, bs, dropout, wd, labelsmooth in itertools.product(lr_list, bs_list, do_list, wd_list, ls_list):
        print(f"\n===== Running new experiment with LR={lr}, BS={bs}, DO={dropout}, WD={wd}, LS={labelsmooth} =====")
        if bs % 2 != 0:
            print(f"[SKIP] Batch size {bs} is not even. Skipping this combination.")
            continue
            
        result = run_one(
            manifest=args.manifest, outdir=args.outdir,
            lr=lr, bs=bs, dropout=dropout, wd=wd, labelsmooth=labelsmooth,
            epochs=args.epochs, warmup_epochs=args.warmup_epochs,
            seed=args.seed, num_workers=args.num_workers,
            mixup_alpha=args.mixup_alpha, cutmix_alpha=args.cutmix_alpha,
            mix_prob=args.mix_prob, switch_prob=args.switch_prob,
            patience=args.patience, in_chans=args.in_chans
        )
        summary_results.append(result)

    # Save all results to a single CSV file
    if summary_results:
        df = pd.DataFrame(summary_results)
        df.to_csv(Path(args.outdir) / "sweep_summary.csv", index=False)
        print("\n--- Sweep Complete ---")
        print("Results saved to:", Path(args.outdir) / "sweep_summary.csv")
        print("\nBest run based on 'best_val_macro_f1':")
        best_run = df.loc[df['best_val_macro_f1'].idxmax()]
        print(best_run)
    else:
        print("\nNo successful runs to summarize.")


if __name__ == "__main__":
    main()