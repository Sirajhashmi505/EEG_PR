# Simple lightweight CNN for Alzheimer's classification from K×F RGB images
# NOW WITH RESUME CAPABILITY: Skips trials that have already been completed.

import os, json, math, time, argparse, random, shutil
from pathlib import Path
from collections import defaultdict
from itertools import product

import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, BatchSampler
from torchvision import transforms
from sklearn.metrics import f1_score, accuracy_score, classification_report

# ========= DEFAULTS (edit if needed) =========
DEFAULT_MANIFEST = "/home/user/siraj/Project (2)-001/Project/features/stft_norm/images_rgb/K9/manifest_224_stft_balanced_smote.csv"
DEFAULT_OUTDIR   = "/home/user/siraj/Project (2)-001/Project/stft_norm/K9/runs_lightcnn"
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
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False)
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)
    def forward(self, x):
        return self.act(self.bn(self.pw(self.dw(x))))

class LightCNN(nn.Module):
    def __init__(self, num_classes: int = 3, in_chans: int = 3, width: int = 32, dropout: float = 0.3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_chans, width, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
        )
        self.stage1 = nn.Sequential(DSConvBlock(width, width, stride=1), DSConvBlock(width, width*2, stride=2))
        self.stage2 = nn.Sequential(DSConvBlock(width*2, width*2, stride=1), DSConvBlock(width*2, width*4, stride=2))
        self.stage3 = nn.Sequential(DSConvBlock(width*4, width*4, stride=1), DSConvBlock(width*4, width*8, stride=2))
        self.stage4 = nn.Sequential(DSConvBlock(width*8, width*8, stride=1), DSConvBlock(width*8, width*8, stride=2))
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1,1)), nn.Flatten(),
            nn.Dropout(dropout), nn.Linear(width*8, num_classes)
        )
    def forward(self, x):
        x = self.stem(x); x = self.stage1(x); x = self.stage2(x); x = self.stage3(x); x = self.stage4(x)
        return self.head(x)

# ---------- Utils ----------
def compute_class_weights(ds: ManifestImageDataset, n_classes: int) -> torch.Tensor:
    counts = np.zeros(n_classes, dtype=np.float64)
    for _, y, _ in ds: counts[y]+=1
    counts[counts==0] = 1.0
    inv = 1.0 / counts
    return torch.tensor(inv * (n_classes / inv.sum()), dtype=torch.float32)

def cosine_with_warmup_lambda(total_steps, warmup_steps):
    def fn(step):
        if step < warmup_steps: return float(step + 1) / float(max(1, warmup_steps))
        progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    return fn

@torch.no_grad()
def eval_epoch(model, loader, device):
    model.eval(); ce = nn.CrossEntropyLoss(reduction="sum")
    total, n = 0.0, 0
    y_true, y_pred = [], []
    for xb, yb, _ in loader:
        xb = xb.to(device, non_blocking=True); yb = yb.to(device, non_blocking=True)
        logits = model(xb)
        total += ce(logits, yb).item(); n += yb.size(0)
        y_true.append(yb.cpu().numpy()); y_pred.append(logits.argmax(1).cpu().numpy())
    y_true = np.concatenate(y_true); y_pred = np.concatenate(y_pred)
    loss = total/n if n > 0 else 0
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    acc = accuracy_score(y_true, y_pred)
    return loss, macro_f1, acc, y_true, y_pred

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def plot_losses(train_losses, val_losses, out_path):
    plt.figure(figsize=(10, 6)); plt.plot(train_losses, label="Train Loss"); plt.plot(val_losses, label="Validation Loss")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("Train vs. Validation Loss"); plt.legend(); plt.grid(True)
    plt.savefig(out_path); plt.close()

# ---------- Train & Evaluate Function for one Trial ----------
def run_trial(config: dict, run_dir: Path):
    set_seed(config["seed"])
    run_dir.mkdir(parents=True, exist_ok=False)
    
    shutil.copy(config["manifest"], run_dir/"manifest_used.csv")
    with open(run_dir/"hyperparams.json", "w") as f: json.dump(config, f, indent=2)

    use_amp = torch.cuda.is_available()
    device = torch.device("cuda" if use_amp else "cpu")
    print(f"Device: {device}"); print(f"GPU: {torch.cuda.get_device_name(0)}" if use_amp else "CPU")

    train_tfm = transforms.Compose([
        transforms.Resize((config["img_size"], config["img_size"]), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(), transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    val_test_tfm = transforms.Compose([
        transforms.Resize((config["img_size"], config["img_size"]), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    train_ds = ManifestImageDataset(config["manifest"], "train", tfm=train_tfm)
    val_ds = ManifestImageDataset(config["manifest"], "val", label2idx=train_ds.label2idx, tfm=val_test_tfm)
    test_ds = ManifestImageDataset(config["manifest"], "test", label2idx=train_ds.label2idx, tfm=val_test_tfm)
    has_test = len(test_ds) > 0

    with open(run_dir/"label2idx.json", "w") as f: json.dump(train_ds.label2idx, f, indent=2)
    n_classes = len(train_ds.label2idx)
    class_weights = compute_class_weights(train_ds, n_classes).to(device)

    train_sampler = SubjectMixBatchSampler(train_ds, batch_size=config["bs"], drop_last=True)
    train_loader = DataLoader(train_ds, batch_sampler=train_sampler, num_workers=config["num_workers"], pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=config["bs"], shuffle=False, num_workers=config["num_workers"], pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=config["bs"], shuffle=False, num_workers=config["num_workers"], pin_memory=True) if has_test else None

    model = LightCNN(num_classes=n_classes, width=config["width"], dropout=config["dropout"]).to(device)
    print(f"Trainable params: {count_params(model)/1e6:.3f} M")

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["wd"])
    total_steps, warmup_steps = config["epochs"] * len(train_loader), config["warmup_epochs"] * len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=cosine_with_warmup_lambda(total_steps, warmup_steps))
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    best_f1, best_epoch, patience, max_patience = -1.0, -1, config["patience"], config["patience"]
    train_losses, val_losses = [], []
    for epoch in range(1, config["epochs"]+1):
        model.train()
        running, n_seen = 0.0, 0
        for xb, yb, _ in train_loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=use_amp):
                loss = criterion(model(xb), yb)
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update(); scheduler.step()
            running += loss.item() * xb.size(0); n_seen += xb.size(0)
        
        epoch_train_loss = running/n_seen if n_seen > 0 else 0
        val_loss, val_f1, val_acc, val_y_true, val_y_pred = eval_epoch(model, val_loader, device)
        train_losses.append(epoch_train_loss); val_losses.append(val_loss)
        print(f"Epoch {epoch:03d} | train_loss={epoch_train_loss:.4f} | val_loss={val_loss:.4f} | val_macroF1={val_f1:.4f} | val_acc={val_acc:.4f}")

        if val_f1 > best_f1:
            best_f1, best_epoch, patience = val_f1, epoch, max_patience
            torch.save({"model": model.state_dict()}, run_dir/"best.ckpt")
            with open(run_dir/"val_report.txt", "w") as f: f.write(classification_report(val_y_true, val_y_pred, digits=4, zero_division=0))
        else:
            patience -= 1
            if patience == 0:
                print(f"Early stopping at epoch {epoch} (best @ {best_epoch}, F1={best_f1:.4f})"); break
    
    plot_losses(train_losses, val_losses, run_dir/"loss_curve.png")

    ckpt = torch.load(run_dir/"best.ckpt", map_location="cpu"); model.load_state_dict(ckpt["model"])
    val_loss, val_f1, val_acc, val_y_true, val_y_pred = eval_epoch(model, val_loader, device)
    print("\n[Best model] VAL results:"); print(classification_report(val_y_true, val_y_pred, digits=4, zero_division=0))

    results = {
        "trial_name": run_dir.name, **config, "params_M": round(count_params(model)/1e6, 3),
        "best_epoch": best_epoch, "stopped_epoch": epoch, "best_val_macro_f1": val_f1, "best_val_accuracy": val_acc
    }
    if test_loader:
        test_loss, test_f1, test_acc, test_y_true, test_y_pred = eval_epoch(model, test_loader, device)
        test_report_str = classification_report(test_y_true, test_y_pred, digits=4, zero_division=0)
        print("\n[Best model] TEST results:"); print(test_report_str)
        with open(run_dir/"test_report.txt", "w") as f: f.write(test_report_str)
        results.update({"test_macro_f1": test_f1, "test_accuracy": test_acc})
    
    # Save results of this trial to its own directory
    with open(run_dir/"results.json", "w") as f: json.dump(results, f, indent=2)

# ---------- Main Tuning Function ----------
def main():
    ap = argparse.ArgumentParser(description="Hyperparameter tuning for LightCNN with resume capability.")
    ap.add_argument("--manifest", type=str, default=DEFAULT_MANIFEST)
    ap.add_argument("--outdir", type=str, default=DEFAULT_OUTDIR)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--warmup_epochs", type=int, default=5)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--img_size", type=int, default=224, choices=[224,299])
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--patience", type=int, default=15, help="Epochs to wait for improvement.")
    args = ap.parse_args()

    param_grid = {
        'lr': [5e-5,1e-4,1e-5], 'wd': [1e-4,1e-5],
        'width': [32,64], 'dropout': [0.3,0.4]
    }
    
    keys, values = zip(*param_grid.items())
    trial_params_list = [dict(zip(keys, v)) for v in product(*values)]
    base_outdir = Path(args.outdir); base_outdir.mkdir(exist_ok=True)
    print(f"Starting/Resuming hyperparameter tuning for {len(trial_params_list)} trials...")

    for i, params in enumerate(trial_params_list):
        # Create a deterministic (predictable) name for the trial directory
        trial_name = f"lr_{params['lr']:.0e}_wd_{params['wd']:.0e}_w_{params['width']}_do_{params['dropout']}"
        run_dir = base_outdir / trial_name
        
        print(f"\n{'='*20} TRIAL {i+1}/{len(trial_params_list)} ({trial_name}) {'='*20}")
        
        # === CHECK AND SKIP LOGIC ===
        if run_dir.exists() and (run_dir / "best.ckpt").exists():
            print(f"Skipping trial, results already exist in: {run_dir}")
            continue
        
        config = vars(args).copy(); config.update(params)
        print("CONFIG:", json.dumps(config, indent=2))
        
        try:
            # Pass the designated directory to the trial runner
            run_trial(config, run_dir)
        except Exception as e:
            print(f"!!!!!! TRIAL {i+1} FAILED with error: {e} !!!!!!")
            if run_dir.exists(): shutil.rmtree(run_dir) # Clean up failed run
            with open(base_outdir / "failed_trials.log", "a") as f:
                f.write(json.dumps({"trial_name": trial_name, "error": str(e)}) + "\n")

    # After the loop, consolidate results from all completed trial folders
    all_results = []
    for trial_dir in base_outdir.iterdir():
        if trial_dir.is_dir() and (trial_dir / "results.json").exists():
            with open(trial_dir / "results.json", "r") as f:
                all_results.append(json.load(f))

    if not all_results:
        print("\nNo trials completed successfully.")
        return
        
    results_df = pd.DataFrame(all_results).sort_values(by="best_val_macro_f1", ascending=False)
    print("\n\n" + "="*20 + " TUNING SUMMARY " + "="*20)
    print(results_df)
    summary_path = base_outdir / "tuning_summary.csv"
    results_df.to_csv(summary_path, index=False)
    print(f"\nConsolidated tuning summary saved to: {summary_path}")

if __name__ == "__main__":
    main()

