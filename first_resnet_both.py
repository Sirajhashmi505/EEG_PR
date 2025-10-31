import os, json, math, time, argparse, random, shutil
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, BatchSampler
from torchvision import transforms, models
from sklearn.metrics import f1_score, classification_report

# ===================== DEFAULT PATHS (edit if needed) =====================
DEFAULT_MANIFEST = "/home/user/siraj/Project (2)-001/Project/features/cwt_norm/images_rgb/K6/manifest_224_cwt_balanced_smote.csv"
DEFAULT_OUTDIR   = "/home/user/siraj/Project (2)-001/Project/cwt_norm/K6/res34_bal"
# =========================================================================

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

# --------------------------- Dataset & Sampler ---------------------------
class ManifestImageDataset(Dataset):
    """
    Expects a manifest CSV with columns:
      image_path, subject, label, split in {train,val,test}
    """
    def __init__(self, manifest_csv, split, label2idx=None, tfm=None):
        df = pd.read_csv(manifest_csv)
        df = df[df["split"].str.lower() == split.lower()].reset_index(drop=True)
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
    """
    Builds batches that interleave indices from different subjects,
    reducing subject dominance in each batch.
    """
    def __init__(self, dataset: ManifestImageDataset, batch_size: int, drop_last: bool=False):
        self.batch_size = batch_size
        self.drop_last = drop_last
        groups = defaultdict(list)
        for idx, it in enumerate(dataset.items):
            groups[it["subject"]].append(idx)
        # randomized order per subject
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
                    active.remove(s); continue
                batch.append(local[s].pop())
                if len(batch) == self.batch_size:
                    yield batch; batch = []
            random.shuffle(active)
        if (not self.drop_last) and len(batch) > 0:
            yield batch

    def __len__(self):
        total = sum(len(ixs) for ixs in self.groups.values())
        return (total // self.batch_size) if self.drop_last else ((total + self.batch_size - 1) // self.batch_size)

# --------------------------- Model ---------------------------
def build_model(arch: str, num_classes: int):
    arch = arch.lower()
    if arch == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    elif arch == "resnet34":
        m = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
    else:
        raise ValueError("arch must be resnet18 or resnet34")
    in_features = m.fc.in_features
    m.fc = nn.Linear(in_features, num_classes)
    return m

def compute_class_weights(ds: ManifestImageDataset, n_classes: int) -> torch.Tensor:
    counts = np.zeros(n_classes, dtype=np.float64)
    for _, y, _ in ds:
        counts[y] += 1
    counts[counts == 0] = 1.0
    inv = 1.0 / counts
    w = inv * (n_classes / inv.sum())
    return torch.tensor(w, dtype=torch.float32)

def cosine_with_warmup_lambda(total_steps, warmup_ratio=0.10):
    warm = max(1, int(total_steps * warmup_ratio))
    def fn(step):
        if step < warm:
            return float(step + 1) / float(warm)
        progress = (step - warm) / float(max(1, total_steps - warm))
        return 0.5 * (1.0 + math.cos(math.pi * (1.0 - progress)))
    return fn

# --------------------------- Evaluation ---------------------------
@torch.no_grad()
def eval_epoch(model, loader, device):
    model.eval()
    ce = nn.CrossEntropyLoss(reduction="sum")
    total, n = 0.0, 0
    y_true, y_pred = [], []
    for xb, yb, _ in loader:
        xb = xb.to(device); yb = yb.to(device)
        logits = model(xb)
        total += ce(logits, yb).item(); n += yb.size(0)
        y_true.append(yb.cpu().numpy()); y_pred.append(logits.argmax(1).cpu().numpy())
    y_true = np.concatenate(y_true); y_pred = np.concatenate(y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    report = classification_report(y_true, y_pred, digits=4)
    return total / n, macro_f1, report

# --------------------------- Temperature Scaling ---------------------------
class TemperatureScaler(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.temperature = nn.Parameter(torch.ones(1) * 1.0)
    def forward(self, x):
        return self.model(x) / self.temperature.clamp(min=0.05, max=10.0)
    @torch.no_grad()
    def fit_temperature(self, loader, device, max_iter=200, lr=0.01):
        self.model.eval()
        opt = torch.optim.LBFGS([self.temperature], lr=lr, max_iter=max_iter)
        nll = nn.CrossEntropyLoss()
        logits_list, ys_list = [], []
        for xb, yb, _ in loader:
            xb = xb.to(device)
            logits_list.append(self.model(xb).cpu())
            ys_list.append(yb)
        logits = torch.cat(logits_list).to(device)
        ys = torch.cat(ys_list).to(device)
        def closure():
            opt.zero_grad()
            loss = nll(logits / self.temperature, ys)
            loss.backward()
            return loss
        opt.step(closure)
        return float(self.temperature.item())

# --------------------------- Main Train ---------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=str, default=DEFAULT_MANIFEST)
    ap.add_argument("--outdir",   type=str, default=DEFAULT_OUTDIR)
    ap.add_argument("--arch",     type=str, default="resnet18", choices=["resnet18", "resnet34"])
    ap.add_argument("--epochs",   type=int, default=100)
    ap.add_argument("--bs",       type=int, default=64)
    ap.add_argument("--seed",     type=int, default=1337)
    ap.add_argument("--labelsmooth", type=float, default=0.02)
    ap.add_argument("--lr",       type=float, default=0.0003)
    ap.add_argument("--wd",       type=float, default=0.0001)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--num_workers", type=int, default=4)
    args = ap.parse_args()

    set_seed(args.seed)

    # Run dir
    stamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.outdir) / f"{args.arch}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.manifest, run_dir / "manifest_used.csv")

    # Save hyperparams
    with open(run_dir / "hyperparams.json", "w") as f:
        json.dump({
            "arch": args.arch, "epochs": args.epochs, "bs": args.bs, "seed": args.seed,
            "lr": args.lr, "weight_decay": args.wd, "label_smoothing": args.labelsmooth,
            "warmup_ratio": 0.10, "patience": args.patience
        }, f, indent=2)

    use_amp = torch.cuda.is_available()
    device = torch.device("cuda" if use_amp else "cpu")
    print("Device:", device)
    if use_amp: print("GPU:", torch.cuda.get_device_name(0))

    # 224x224, 3-ch, ImageNet normalization
    train_tfm = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_tfm = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    # Datasets
    train_ds = ManifestImageDataset(args.manifest, split="train", tfm=train_tfm)
    val_ds = ManifestImageDataset(args.manifest, split="val", label2idx=train_ds.label2idx, tfm=eval_tfm)
    try:
        test_ds = ManifestImageDataset(args.manifest, split="test", label2idx=train_ds.label2idx, tfm=eval_tfm)
        has_test = len(test_ds) > 0
    except Exception:
        test_ds = None; has_test = False

    with open(run_dir/"label2idx.json", "w") as f:
        json.dump(train_ds.label2idx, f, indent=2)

    n_classes = len(train_ds.label2idx)
    class_weights = compute_class_weights(train_ds, n_classes).to(device)

    # Loaders (subject-mixing sampler for train)
    train_sampler = SubjectMixBatchSampler(train_ds, batch_size=args.bs, drop_last=False)
    train_loader = DataLoader(train_ds, batch_sampler=train_sampler, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.bs, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.bs, shuffle=False, num_workers=args.num_workers, pin_memory=True) if has_test else None

    print(f"Train samples: {len(train_ds)} | Batches/epoch: {len(train_loader)}")
    print(f"Val samples:   {len(val_ds)}")

    # Model
    model = build_model(args.arch, n_classes).to(device)

    # Loss / Optim / Sched
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.labelsmooth)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    total_steps = max(1, args.epochs * len(train_loader))
    lr_lambda = cosine_with_warmup_lambda(total_steps, warmup_ratio=0.10)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    # Training
    best_f1, best_epoch, patience = -1.0, -1, args.patience
    for epoch in range(1, args.epochs + 1):
        model.train()
        running, n_seen = 0.0, 0
        for xb, yb, _ in train_loader:
            xb = xb.to(device); yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=use_amp):
                logits = model(xb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer); scaler.update()
            scheduler.step()
            running += loss.item() * yb.size(0); n_seen += yb.size(0)

        val_loss, val_f1, val_report = eval_epoch(model, val_loader, device)
        print(f"Epoch {epoch:03d} | train_loss={running/n_seen:.4f} | val_loss={val_loss:.4f} | val_macroF1={val_f1:.4f}")

        # early stopping on val macro-F1
        if val_f1 > best_f1:
            best_f1, best_epoch, patience = val_f1, epoch, args.patience
            torch.save({
                "model": model.state_dict(),
                "epoch": epoch,
                "best_f1": best_f1,
                "label2idx": train_ds.label2idx,
                "class_weights": class_weights.detach().cpu().numpy().tolist()
            }, run_dir / "best.ckpt")
            with open(run_dir / "val_report.txt", "w") as f: f.write(val_report)
        else:
            patience -= 1
            if patience == 0:
                print(f"Early stopping at epoch {epoch} (best @ {best_epoch}, F1={best_f1:.4f})")
                break

    # Reload best
    ckpt = torch.load(run_dir / "best.ckpt", map_location="cpu")
    model.load_state_dict(ckpt["model"])

    # Final val
    val_loss, val_f1, val_report = eval_epoch(model, val_loader, device)
    print("\n[Best model] VAL macro-F1 (uncalibrated):", f"{val_f1:.4f}")
    with open(run_dir / "val_report.txt", "w") as f: f.write(val_report)

    # Temperature scaling (on val)
    scaler_t = TemperatureScaler(model).to(device)
    T = scaler_t.fit_temperature(val_loader, device)
    print(f"[Calibration] learned temperature T = {T:.3f}")
    torch.save({
        "model": model.state_dict(),
        "temperature": T,
        "label2idx": train_ds.label2idx,
        "class_weights": class_weights.detach().cpu().numpy().tolist(),
        "best_f1": best_f1,
        "epoch": best_epoch
    }, run_dir / "best_calibrated.ckpt")

    # Optional test
    if has_test:
        test_loss, test_f1, test_report = eval_epoch(model, test_loader, device)
        print("[Best model] TEST macro-F1 (uncalibrated):", f"{test_f1:.4f}")
        with open(run_dir / "test_report.txt", "w") as f: f.write(test_report)

    # Summary
    with open(run_dir / "training_summary.json", "w") as f:
        json.dump({
            "arch": args.arch,
            "best_val_macro_f1": best_f1,
            "best_epoch": best_epoch,
            "temperature": T
        }, f, indent=2)

if __name__ == "__main__":
    main()