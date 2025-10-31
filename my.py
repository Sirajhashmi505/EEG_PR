# Simple lightweight CNN for Alzheimer's classification from K×F RGB images
# - No timm, no MixUp/CutMix
# - Depthwise-separable conv blocks (tiny param count)
# - Weighted CrossEntropy (class imbalance)
# - Cosine LR with warmup, AMP, early stopping on val macro-F1
# - Saves a timestamped run folder: best.ckpt, reports, configs

import os, json, math, time, argparse, random, shutil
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

# ========= DEFAULTS (edit if needed) =========
DEFAULT_MANIFEST = "/home/user/siraj/Project (2)-001/Project/features/images_rgb/manifest_224_balanced_smote.csv"
DEFAULT_OUTDIR   = "/home/user/siraj/Project (2)-001/Project/runs_lightcnn_bs8_width"
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
# ============================================

def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

# ---------- Dataset ----------
class ManifestImageDataset(Dataset):
    """
    Manifest CSV columns required:
      image_path, subject, label, split ∈ {train,val,test}
    """
    def __init__(self, manifest_csv, split, label2idx=None, tfm=None):
        df = pd.read_csv(manifest_csv)
        df = df[df["split"].str.lower()==split.lower()].reset_index(drop=True)
        if label2idx is None:
            classes = sorted(df["label"].unique().tolist())
            self.label2idx = {c:i for i,c in enumerate(classes)}
        else:
            self.label2idx = label2idx
        self.items = [
            {"path": str(r["image_path"]),
             "label": self.label2idx[str(r["label"])],
             "subject": str(r["subject"])}
            for _, r in df.iterrows()
        ]
        self.tfm = tfm

    def __len__(self): return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        img = Image.open(it["path"]).convert("RGB")
        if self.tfm: img = self.tfm(img)
        return img, it["label"], it["subject"]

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
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False)
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)
    def forward(self, x):
        x = self.dw(x); x = self.pw(x); x = self.bn(x); x = self.act(x)
        return x

class LightCNN(nn.Module):
    """
    Tiny CNN:
      stem -> DSConv x4 with downsampling -> GAP -> Dropout -> Linear
    """
    def __init__(self, num_classes: int = 3, in_chans: int = 3, width: int = 32, dropout: float = 0.3):
        super().__init__()
        # Stem (light conv)
        self.stem = nn.Sequential(
            nn.Conv2d(in_chans, width, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
        )
        # Stages (each downsamples by 2 via stride in first block)
        self.stage1 = nn.Sequential(
            DSConvBlock(width,   width,   stride=1),
            DSConvBlock(width,   width*2, stride=2),  # 1/2 size
        )
        self.stage2 = nn.Sequential(
            DSConvBlock(width*2, width*2, stride=1),
            DSConvBlock(width*2, width*4, stride=2),  # 1/4 size
        )
        self.stage3 = nn.Sequential(
            DSConvBlock(width*4, width*4, stride=1),
            DSConvBlock(width*4, width*8, stride=2),  # 1/8 size
        )
        self.stage4 = nn.Sequential(
            DSConvBlock(width*8, width*8, stride=1),
            DSConvBlock(width*8, width*8, stride=2),  # 1/16 size
        )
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
def compute_class_weights(ds: ManifestImageDataset, n_classes: int) -> torch.Tensor:
    counts = np.zeros(n_classes, dtype=np.float64)
    for _, y, _ in ds:
        counts[y]+=1
    counts[counts==0] = 1.0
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
        xb = xb.to(device, non_blocking=True); yb = yb.to(device, non_blocking=True)
        logits = model(xb)
        total += ce(logits, yb).item(); n += yb.size(0)
        y_true.append(yb.cpu().numpy()); y_pred.append(logits.argmax(1).cpu().numpy())
    y_true = np.concatenate(y_true); y_pred = np.concatenate(y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    acc = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, digits=4)
    return total/n, macro_f1, acc, report

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# ---------- Train ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=str, default=DEFAULT_MANIFEST)
    ap.add_argument("--outdir",   type=str, default=DEFAULT_OUTDIR)
    ap.add_argument("--epochs",   type=int, default=100)
    ap.add_argument("--warmup_epochs", type=int, default=5)
    ap.add_argument("--bs",       type=int, default=8)
    ap.add_argument("--seed",     type=int, default=1337)
    ap.add_argument("--lr",       type=float, default=5e-5)
    ap.add_argument("--wd",       type=float, default=1e-4)
    ap.add_argument("--dropout",  type=float, default=0.4)
    ap.add_argument("--width",    type=int, default=64, help="Base channels; 32 keeps it tiny")
    ap.add_argument("--img_size", type=int, default=224, choices=[224,299], help="Input resize")
    ap.add_argument("--num_workers", type=int, default=4)
    args = ap.parse_args()

    set_seed(args.seed)

    # Run dir
    stamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.outdir) / f"lightcnn_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.manifest, run_dir/"manifest_used.csv")

    with open(run_dir/"hyperparams.json", "w") as f:
        json.dump({
            "epochs": args.epochs, "warmup_epochs": args.warmup_epochs,
            "bs": args.bs, "seed": args.seed, "lr": args.lr, "weight_decay": args.wd,
            "dropout": args.dropout, "width": args.width, "img_size": args.img_size
        }, f, indent=2)

    use_amp = torch.cuda.is_available()
    device = torch.device("cuda" if use_amp else "cpu")
    print("Device:", device)
    if use_amp: print("GPU:", torch.cuda.get_device_name(0))

    # Transforms (NO flips: keep KxF semantics intact)
    tfm = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size), interpolation=transforms.InterpolationMode.BICUBIC),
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
        test_ds = None; has_test = False

    with open(run_dir/"label2idx.json", "w") as f:
        json.dump(train_ds.label2idx, f, indent=2)

    n_classes = len(train_ds.label2idx)
    class_weights = compute_class_weights(train_ds, n_classes).to(device)

    train_sampler = SubjectMixBatchSampler(train_ds, batch_size=args.bs, drop_last=True)
    train_loader  = DataLoader(train_ds, batch_sampler=train_sampler, num_workers=args.num_workers, pin_memory=True)
    val_loader    = DataLoader(val_ds, batch_size=args.bs, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    test_loader   = DataLoader(test_ds, batch_size=args.bs, shuffle=False, num_workers=args.num_workers, pin_memory=True) if has_test else None

    # Model
    model = LightCNN(num_classes=n_classes, in_chans=3, width=args.width, dropout=args.dropout).to(device)
    print(f"Trainable params: {count_params(model)/1e6:.3f} M")

    # Loss / Optim / Sched
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    total_steps  = args.epochs * max(1, len(train_loader))
    warmup_steps = args.warmup_epochs * max(1, len(train_loader))
    lr_lambda = cosine_with_warmup_lambda(total_steps, warmup_steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    # Train loop w/ early stopping (val macro-F1)
    best_f1, best_epoch, patience, max_patience = -1.0, -1, 10, 10
    for epoch in range(1, args.epochs+1):
        model.train()
        running, n_seen = 0.0, 0
        for xb, yb, _ in train_loader:
            xb = xb.to(device, non_blocking=True); yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=use_amp):
                logits = model(xb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer); scaler.update()
            scheduler.step()
            running += loss.item() * xb.size(0); n_seen += xb.size(0)

        val_loss, val_f1, val_acc, val_report = eval_epoch(model, val_loader, device)
        print(f"Epoch {epoch:03d} | train_loss={running/n_seen:.4f} | val_loss={val_loss:.4f} | val_macroF1={val_f1:.4f} | val_acc={val_acc:.4f}")

        if val_f1 > best_f1:
            best_f1, best_epoch, patience = val_f1, epoch, max_patience
            torch.save({
                "model": model.state_dict(),
                "epoch": epoch,
                "best_f1": best_f1,
                "label2idx": train_ds.label2idx
            }, run_dir/"best.ckpt")
            with open(run_dir/"val_report.txt", "w") as f: f.write(val_report)
        else:
            patience -= 1
            if patience == 0:
                print(f"Early stopping at epoch {epoch} (best @ {best_epoch}, F1={best_f1:.4f})")
                break

    # Final eval with best weights
    ckpt = torch.load(run_dir/"best.ckpt", map_location="cpu")
    model.load_state_dict(ckpt["model"])
    val_loss, val_f1, val_acc, val_report = eval_epoch(model, val_loader, device)
    print("\n[Best model] VAL macro-F1:", f"{val_f1:.4f}")
    with open(run_dir/"val_report.txt", "w") as f: f.write(val_report)

    if test_loader is not None:
        test_loss, test_f1, test_acc, test_report = eval_epoch(model, test_loader, device)
        print("[Best model] TEST macro-F1:", f"{test_f1:.4f}", "| acc=", f"{test_acc:.4f}")
        with open(run_dir/"test_report.txt", "w") as f: f.write(test_report)

    with open(run_dir/"training_summary.json", "w") as f:
        json.dump({
            "arch": "LightCNN(DSConv)",
            "best_val_macro_f1": best_f1,
            "best_epoch": best_epoch,
            "params_M": round(count_params(model)/1e6, 3),
            "manifest": str(Path(args.manifest).resolve()),
            "img_size": args.img_size,
            "epochs": args.epochs, "warmup_epochs": args.warmup_epochs,
            "bs": args.bs, "lr": args.lr, "weight_decay": args.wd,
            "dropout": args.dropout, "width": args.width
        }, f, indent=2)

if __name__ == "__main__":
    main()
    import matplotlib.pyplot as plt
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.legend()
    plt.show()
