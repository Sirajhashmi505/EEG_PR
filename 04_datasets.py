# src/08a_train_resnet.py
import os, json, math, argparse, random
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Sampler, BatchSampler
from torchvision import transforms, models

from sklearn.metrics import f1_score, classification_report, confusion_matrix

# ---------------- User-defaults you can change ----------------
DEFAULT_FEATURES_ROOT = "/home/user/siraj/Project (2)-001/Project/features"
DEFAULT_MANIFEST_224  = os.path.join(DEFAULT_FEATURES_ROOT, "images_rgb", "manifest_224.csv")
DEFAULT_OUTDIR        = "runs_resnet"
SEED = 1337
# --------------------------------------------------------------

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

def set_seed(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

# ---------------- Dataset ----------------
class ManifestImageDataset(Dataset):
    def __init__(self, manifest_csv, split, label2idx=None, transforms=None):
        df = pd.read_csv(manifest_csv)
        df = df[df['split'].str.lower()==split.lower()].reset_index(drop=True)
        if label2idx is None:
            labels_sorted = sorted(df['label'].unique().tolist())
            self.label2idx = {lbl:i for i,lbl in enumerate(labels_sorted)}
        else:
            self.label2idx = label2idx
        self.items = []
        for _, r in df.iterrows():
            p = r['image_path']
            self.items.append({
                "path": p,
                "label_idx": self.label2idx[str(r['label'])],
                "subject": str(r['subject']),
                "label_str": str(r['label'])
            })
        self.transforms = transforms

    def __len__(self): return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        img = Image.open(it["path"]).convert("RGB")
        if self.transforms: img = self.transforms(img)
        y = it["label_idx"]
        subj = it["subject"]
        return img, y, subj

# ------------- Subject-mixing BatchSampler -------------
class SubjectMixBatchSampler(BatchSampler):
    """
    Ensures each batch mixes subjects: we cycle through subjects and take at most 1 item
    from the same subject per "round" until the batch is full.
    """
    def __init__(self, dataset: ManifestImageDataset, batch_size: int, drop_last: bool=False):
        self.batch_size = batch_size
        self.drop_last = drop_last
        # group indices by subject
        groups = defaultdict(list)
        for idx, it in enumerate(dataset.items):
            groups[it["subject"]].append(idx)
        # shuffle per subject
        self.groups = {s: random.sample(ixs, k=len(ixs)) for s, ixs in groups.items()}
        self.subjects = list(self.groups.keys())

    def __iter__(self):
        # local copy we can pop from
        local = {s: ixs[:] for s, ixs in self.groups.items()}
        active_subjects = [s for s in self.subjects if len(local[s])>0]
        random.shuffle(active_subjects)
        batch = []
        while len(active_subjects)>0:
            for s in list(active_subjects):
                if len(local[s])==0:
                    active_subjects.remove(s)
                    continue
                batch.append(local[s].pop())
                if len(batch)==self.batch_size:
                    yield batch
                    batch = []
            random.shuffle(active_subjects)
        if (not self.drop_last) and len(batch)>0:
            yield batch

    def __len__(self):
        # approximate
        total = sum(len(ixs) for ixs in self.groups.values())
        return total // self.batch_size

# ---------------- Utils ----------------
def compute_class_weights(train_ds: ManifestImageDataset, n_classes: int):
    counts = np.zeros(n_classes, dtype=np.float64)
    for _, y, _ in train_ds:
        counts[y]+=1
    counts[counts==0]=1.0
    inv = 1.0 / counts
    w = inv * (n_classes / inv.sum())   # normalize
    return torch.tensor(w, dtype=torch.float32)

def build_model(arch: str, num_classes: int):
    arch = arch.lower()
    if arch == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        in_features = m.fc.in_features
        m.fc = nn.Linear(in_features, num_classes)
    elif arch == "resnet34":
        m = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
        in_features = m.fc.in_features
        m.fc = nn.Linear(in_features, num_classes)
    else:
        raise ValueError("arch must be resnet18 or resnet34")
    return m

class TemperatureScaler(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.temperature = nn.Parameter(torch.ones(1)*1.0)

    def forward(self, x):
        logits = self.model(x)
        return logits / self.temperature.clamp(min=0.05, max=10.0)

    @torch.no_grad()
    def predict(self, loader, device):
        self.model.eval()
        all_logits, all_y = [], []
        for xb, yb, _ in loader:
            xb = xb.to(device)
            logits = self.model(xb)
            all_logits.append(logits.cpu())
            all_y.append(yb)
        return torch.cat(all_logits), torch.cat(all_y)

    def fit_temperature(self, loader, device, max_iter=200, lr=0.01):
        self.model.eval()
        opt = torch.optim.LBFGS([self.temperature], lr=lr, max_iter=max_iter)
        nll = nn.CrossEntropyLoss()
        logits, ys = self.predict(loader, device)
        logits = logits.to(device); ys = ys.to(device)

        def eval():
            opt.zero_grad()
            loss = nll(logits / self.temperature, ys)
            loss.backward()
            return loss
        opt.step(eval)
        return float(self.temperature.item())

def cosine_with_warmup_lambda(total_steps, warmup_ratio=0.1):
    warm = int(total_steps*warmup_ratio)
    def fn(step):
        if step < warm:
            return float(step+1)/float(max(1,warm))
        # cosine from 1 -> 0
        progress = (step - warm) / float(max(1, total_steps - warm))
        return 0.5 * (1.0 + math.cos(math.pi * (1.0 - progress)))
    return fn

@torch.no_grad()
def eval_epoch(model, loader, device):
    model.eval()
    ce = nn.CrossEntropyLoss(reduction="sum")
    total_loss, n = 0.0, 0
    y_true, y_pred = [], []
    for xb, yb, _ in loader:
        xb = xb.to(device); yb = yb.to(device)
        logits = model(xb)
        loss = ce(logits, yb)
        total_loss += loss.item(); n += yb.size(0)
        y_true.append(yb.cpu().numpy())
        y_pred.append(logits.argmax(1).cpu().numpy())
    y_true = np.concatenate(y_true); y_pred = np.concatenate(y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    return total_loss/n, macro_f1, y_true, y_pred

def save_checkpoint(path, model, optimizer, scheduler, epoch, best_f1, label2idx, class_weights, temperature=None):
    ckpt = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer else None,
        "scheduler": scheduler.state_dict() if scheduler else None,
        "epoch": epoch,
        "best_f1": best_f1,
        "label2idx": label2idx,
        "class_weights": class_weights.cpu().numpy().tolist(),
        "temperature": float(temperature) if temperature is not None else None
    }
    torch.save(ckpt, path)

def main():
    set_seed()

    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=str, default=DEFAULT_MANIFEST_224, help="Path to 224-manifest CSV (original or augmented).")
    ap.add_argument("--outdir", type=str, default=DEFAULT_OUTDIR, help="Where to save runs/checkpoints.")
    ap.add_argument("--arch", type=str, default="resnet18", choices=["resnet18","resnet34"])
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--label_smoothing", type=float, default=0.1)
    ap.add_argument("--warmup_ratio", type=float, default=0.1)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--num_workers", type=int, default=4)
    args = ap.parse_args()

    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Transforms: keep deterministic spatial mapping (no flips/crops)
    tfm = transforms.Compose([
        transforms.Resize((224,224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    # Datasets (train/val/test if present)
    train_ds = ManifestImageDataset(args.manifest, split="train", transforms=tfm)
    val_ds   = ManifestImageDataset(args.manifest, split="val",   label2idx=train_ds.label2idx, transforms=tfm)

    # optional test set
    try:
        test_ds = ManifestImageDataset(args.manifest, split="test", label2idx=train_ds.label2idx, transforms=tfm)
        has_test = len(test_ds) > 0
    except Exception:
        has_test = False
        test_ds = None

    num_classes = len(train_ds.label2idx)
    class_weights = compute_class_weights(train_ds, num_classes).to(device)

    # Loaders with subject-mixing batches
    train_sampler = SubjectMixBatchSampler(train_ds, batch_size=args.bs, drop_last=True)
    train_loader = DataLoader(train_ds, batch_sampler=train_sampler, num_workers=args.num_workers, pin_memory=True)

    val_loader   = DataLoader(val_ds, batch_size=args.bs, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    test_loader  = DataLoader(test_ds, batch_size=args.bs, shuffle=False, num_workers=args.num_workers, pin_memory=True) if has_test else None

    # Model
    model = build_model(args.arch, num_classes=num_classes).to(device)

    # Loss / Optim / Sched
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)

    total_steps = args.epochs * len(train_loader)
    lr_lambda = cosine_with_warmup_lambda(total_steps, warmup_ratio=args.warmup_ratio)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

    # Train loop with early stopping on val macro-F1
    best_f1, best_epoch, patience = -1.0, -1, args.patience
    for epoch in range(1, args.epochs+1):
        model.train()
        running = 0.0; n_seen = 0
        for xb, yb, _ in train_loader:
            xb = xb.to(device); yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                logits = model(xb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running += loss.item() * yb.size(0); n_seen += yb.size(0)

        val_loss, val_f1, _, _ = eval_epoch(model, val_loader, device)
        print(f"Epoch {epoch:03d} | train_loss={running/n_seen:.4f} | val_loss={val_loss:.4f} | val_macroF1={val_f1:.4f}")

        # Early stopping
        if val_f1 > best_f1:
            best_f1, best_epoch, patience = val_f1, epoch, args.patience
            save_checkpoint(outdir/"best.ckpt", model, optimizer, scheduler, epoch, best_f1, train_ds.label2idx, class_weights)
        else:
            patience -= 1
            if patience == 0:
                print(f"Early stopping at epoch {epoch} (best @ {best_epoch}, F1={best_f1:.4f})")
                break

    # Load best and evaluate
    ckpt = torch.load(outdir/"best.ckpt", map_location="cpu")
    model.load_state_dict(ckpt["model"])
    val_loss, val_f1, y_true, y_pred = eval_epoch(model, val_loader, device)
    print("\n[Best model] VAL macro-F1 (uncalibrated):", f"{val_f1:.4f}")
    print(classification_report(y_true, y_pred, target_names=[k for k,_ in sorted(train_ds.label2idx.items(), key=lambda x:x[1])]))

    # Temperature scaling on VAL
    scaler_t = TemperatureScaler(model).to(device)
    T = scaler_t.fit_temperature(val_loader, device)
    print(f"[Calibration] learned temperature T = {T:.3f}")

    # Save with temperature
    save_checkpoint(outdir/"best_calibrated.ckpt", model, optimizer=None, scheduler=None,
                    epoch=best_epoch, best_f1=best_f1, label2idx=train_ds.label2idx,
                    class_weights=class_weights, temperature=T)

    # Evaluate with temperature (val & optional test)
    def eval_with_temp(loader, name):
        model.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for xb, yb, _ in loader:
                xb = xb.to(device); yb = yb.to(device)
                logits = model(xb) / max(T, 1e-6)
                y_true.append(yb.cpu().numpy())
                y_pred.append(logits.argmax(1).cpu().numpy())
        y_true = np.concatenate(y_true); y_pred = np.concatenate(y_pred)
        f1 = f1_score(y_true, y_pred, average="macro")
        print(f"[Calibrated] {name} macro-F1: {f1:.4f}")
        return f1

    eval_with_temp(val_loader, "VAL")
    if has_test:
        _, test_f1, _, _ = eval_epoch(model, test_loader, device)
        print("[Best model] TEST macro-F1 (uncalibrated):", f"{test_f1:.4f}")
        eval_with_temp(test_loader, "TEST")

    # Save label map & config
    cfg = {
        "arch": args.arch,
        "num_classes": num_classes,
        "label2idx": train_ds.label2idx,
        "class_weights": ckpt["class_weights"],
        "best_val_macro_f1": best_f1
    }
    with open(outdir/"training_summary.json", "w") as f:
        json.dump(cfg, f, indent=2)

if __name__ == "__main__":
    main()