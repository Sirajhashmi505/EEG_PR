# -*- coding: utf-8 -*-
import os, json, math, time, argparse, random, shutil, itertools
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, BatchSampler
from torchvision import transforms, models
from sklearn.metrics import f1_score, accuracy_score, classification_report

# ===================== DEFAULT PATHS (edit if needed) =====================
DEFAULT_MANIFEST = "/home/user/siraj/Project (2)-001/Project/features/stft_norm/images_rgb/K9/manifest_224_stft_balanced_smote.csv"
DEFAULT_OUTDIR   = "/home/user/siraj/Project (2)-001/Project/stft_norm/K9/vgg16bn_runs"
# ==========================================================================

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# --------- DEFAULT SWEEP (auto-runs if you just execute the script) ---------
DEFAULT_SWEEP_LRS      = [1e-4]
DEFAULT_SWEEP_BATCHES  = [32]
DEFAULT_SWEEP_DROPOUTS = [0.5]

# Global defaults
DEFAULT_EPOCHS         = 50
DEFAULT_LABELSMOOTH    = 0.1
DEFAULT_WEIGHT_DECAY   = 5e-5
DEFAULT_EMA_DECAY      = 0.999      # set 0.0 to disable
DEFAULT_TTA_EVAL       = True       # horizontal flip TTA at eval
DEFAULT_USE_AUG        = True       # train-time augmentations (includes flips/rot)
DEFAULT_GRAD_CLIP      = 1.0
DEFAULT_SEED           = 1337
DEFAULT_NUM_WORKERS    = 4
DEFAULT_GRAD_ACCUM     = 1
DEFAULT_PATIENCE       = 10

def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def parse_float_list(s, default):
    if s is None or s.strip()=="":
        return list(default)
    return [float(x) for x in s.split(",")]

def parse_int_list(s, default):
    if s is None or s.strip()=="":
        return list(default)
    return [int(x) for x in s.split(",")]

# ---------------- Dataset & Sampler ----------------
class ManifestImageDataset(Dataset):
    """
    Manifest CSV columns required:
      path (or image_path), subject, label, split ∈ {train,val,test}
    This version accepts either 'path' or 'image_path' column name.
    """
    def __init__(self, manifest_csv, split, label2idx=None, tfm=None):
        df = pd.read_csv(manifest_csv)
        # normalize column names
        if "path" not in df.columns and "image_path" in df.columns:
            df = df.rename(columns={"image_path": "path"})
        mask = df["split"].astype(str).str.strip().str.lower() == str(split).lower()
        df = df[mask].reset_index(drop=True)

        if label2idx is None:
            classes = sorted(df["label"].astype(str).unique().tolist())
            self.label2idx = {c:i for i,c in enumerate(classes)}
        else:
            self.label2idx = label2idx

        items = []
        for _, r in df.iterrows():
            lab = str(r["label"])
            if lab not in self.label2idx:
                continue
            items.append({
                "path": str(r["path"]),
                "label": self.label2idx[lab],
                "subject": str(r["subject"])
            })

        self.items = items
        self.tfm = tfm

    def __len__(self): return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        img = Image.open(it["path"]).convert("RGB")
        if self.tfm: img = self.tfm(img)
        return img, it["label"], it["subject"]

class SubjectMixBatchSampler(BatchSampler):
    """Mix subjects inside each batch to reduce subject dominance."""
    def __init__(self, dataset: ManifestImageDataset, batch_size: int, drop_last: bool=False):
        self.batch_size = batch_size; self.drop_last = drop_last
        groups = defaultdict(list)
        for idx, it in enumerate(dataset.items):
            groups[it["subject"]].append(idx)
        # shuffled lists per subject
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
        return (total // self.batch_size) if self.drop_last else ((total + self.batch_size - 1)//self.batch_size)

# ---------------- Model & Utils ----------------
def build_vgg16bn(num_classes: int, dropout_p: float):
    m = models.vgg16_bn(weights=models.VGG16_BN_Weights.IMAGENET1K_V1)
    # classifier: [0]Lin, [1]ReLU, [2]Drop, [3]Lin, [4]ReLU, [5]Drop, [6]Lin
    if hasattr(m, "classifier") and len(m.classifier) == 7:
        m.classifier[2] = nn.Dropout(p=float(dropout_p))
        m.classifier[5] = nn.Dropout(p=float(dropout_p))
        last_in = m.classifier[-1].in_features
        m.classifier[-1] = nn.Linear(last_in, num_classes)
    else:
        last_in = m.classifier[-1].in_features
        m.classifier[-1] = nn.Linear(last_in, num_classes)
    return m

def compute_class_weights(ds: ManifestImageDataset, n_classes: int) -> torch.Tensor:
    counts = np.zeros(n_classes, dtype=np.float64)
    for _, y, _ in ds:
        counts[y]+=1
    counts[counts==0] = 1.0
    inv = 1.0 / counts
    w = inv * (n_classes / inv.sum())
    return torch.tensor(w, dtype=torch.float32)

def cosine_with_warmup_lambda(total_steps, warmup_ratio=0.10):
    warm = max(1, int(total_steps*warmup_ratio))
    def fn(step):
        if step < warm:
            return float(step+1)/float(warm)
        progress = (step - warm) / float(max(1, total_steps - warm))
        return 0.5*(1.0 + math.cos(math.pi*(1.0 - progress)))
    return fn

class EMA:
    """Exponential Moving Average of model params for sharper eval."""
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {n: p.detach().clone()
                       for n, p in model.named_parameters() if p.requires_grad}
        self.backup = {}

    @torch.no_grad()
    def update(self, model):
        for n, p in model.named_parameters():
            if not p.requires_grad: continue
            self.shadow[n].mul_(self.decay).add_(p.detach(), alpha=1-self.decay)

    def apply_to(self, model):
        self.backup = {}
        for n, p in model.named_parameters():
            if not p.requires_grad: continue
            self.backup[n] = p.data.clone()
            p.data.copy_(self.shadow[n])

    def restore(self, model):
        for n, p in model.named_parameters():
            if not p.requires_grad: continue
            if n in self.backup:
                p.data.copy_(self.backup[n])
        self.backup = {}

@torch.no_grad()
def eval_epoch(model, loader, device, return_details=False, tta=False):
    model.eval()
    ce = nn.CrossEntropyLoss(reduction="sum")
    total, n = 0.0, 0
    y_true, y_pred, subj_all = [], [], []

    for xb, yb, sb in loader:
        xb = xb.to(device); yb = yb.to(device)
        logits = model(xb)
        if tta:
            logits = (logits + model(torch.flip(xb, dims=[3]))) / 2
        total += ce(logits, yb).item(); n += yb.size(0)

        y_true.append(yb.cpu().numpy())
        y_pred.append(logits.argmax(1).cpu().numpy())
        subj_all.extend(list(sb))

    y_true = np.concatenate(y_true) if len(y_true)>0 else np.array([])
    y_pred = np.concatenate(y_pred) if len(y_pred)>0 else np.array([])

    if n == 0:
        macro_f1, acc = float("nan"), float("nan")
        report = "No samples."
    else:
        macro_f1 = f1_score(y_true, y_pred, average="macro")
        acc = accuracy_score(y_true, y_pred)
        report = classification_report(y_true, y_pred, digits=4)

    if return_details:
        return total/n if n>0 else float("nan"), macro_f1, acc, report, {
            "y_true": y_true, "y_pred": y_pred, "subjects": np.array(subj_all)
        }
    return total/n if n>0 else float("nan"), macro_f1, acc, report

def compute_subject_metrics(details):
    y_true  = details["y_true"]
    y_pred  = details["y_pred"]
    subjects= details["subjects"]

    if y_true.size == 0:
        return float("nan"), float("nan"), pd.DataFrame(columns=[
            "subject","n_images","per_subject_accuracy","true_label_mode","pred_label_mode"
        ])

    rows = []
    subj_ids = np.unique(subjects)
    per_subj_acc = []

    for s in subj_ids:
        mask = (subjects == s)
        t = y_true[mask]
        p = y_pred[mask]
        acc = float((t == p).mean()) if t.size > 0 else float("nan")
        true_mode = int(pd.Series(t).mode().iloc[0]) if t.size>0 else -1
        pred_mode = int(pd.Series(p).mode().iloc[0]) if p.size>0 else -1
        rows.append({
            "subject": s,
            "n_images": int(mask.sum()),
            "per_subject_accuracy": acc,
            "true_label_mode": true_mode,
            "pred_label_mode": pred_mode
        })
        if not math.isnan(acc):
            per_subj_acc.append(acc)

    mean_per_subject_acc = float(np.mean(per_subj_acc)) if len(per_subj_acc)>0 else float("nan")
    majority_vote_acc = float(np.mean([r["true_label_mode"] == r["pred_label_mode"] for r in rows])) if len(rows)>0 else float("nan")
    df = pd.DataFrame(rows)
    return mean_per_subject_acc, majority_vote_acc, df

# ---- Temperature scaling (on val logits) ----
class TemperatureScaler(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.temperature = nn.Parameter(torch.ones(1)*1.0)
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
            logits_list.append(self.model(xb).cpu()); ys_list.append(yb)
        if len(logits_list) == 0:
            return float(self.temperature.item())
        logits = torch.cat(logits_list).to(device)
        ys = torch.cat(ys_list).to(device)
        def closure():
            opt.zero_grad()
            loss = nll(logits / self.temperature, ys)
            loss.backward(); return loss
        opt.step(closure)
        return float(self.temperature.item())

# ----------------- helper: stable run dir & atomic save -----------------
def run_dir_for(outdir, lr, bs, dropout):
    # stable directory per hyperparam combo (no timestamp)
    lr_tag = f"{lr:.0e}".replace("+", "")
    do_tag = f"{dropout:.2f}".rstrip("0").rstrip(".")
    return Path(outdir) / f"lr{lr_tag}_bs{bs}_do{do_tag}" / "vgg16bn"

def atomic_save(obj, path: Path, tmp_suffix=".tmp"):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + tmp_suffix)
    torch.save(obj, tmp)
    tmp.replace(path)

# ---------------- Single Run (with RESUME) ----------------
def run_one(manifest, outdir, lr, bs, dropout, epochs, seed, num_workers,
            weight_decay=DEFAULT_WEIGHT_DECAY, label_smooth=DEFAULT_LABELSMOOTH, patience=DEFAULT_PATIENCE,
            use_aug=DEFAULT_USE_AUG, tta_eval=DEFAULT_TTA_EVAL,
            grad_clip=DEFAULT_GRAD_CLIP, ema_decay=DEFAULT_EMA_DECAY, grad_accum_steps=DEFAULT_GRAD_ACCUM,
            force=False):

    set_seed(seed)
    use_amp = torch.cuda.is_available()
    device = torch.device("cuda" if use_amp else "cpu")

    run_dir = run_dir_for(outdir, lr, bs, dropout)
    if force and run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    # if a finished summary exists, skip
    summary_path = run_dir / "training_summary.json"
    if summary_path.exists() and not force:
        print(f"[skip] finished run exists: {run_dir}")
        with open(summary_path, "r") as f:
            return json.load(f)

    # Save manifest used (idempotent)
    try:
        shutil.copy(manifest, run_dir/"manifest_used.csv")
    except Exception:
        pass

    # ---------- Transforms ----------
    if use_aug:
        # WARNING: includes flips/rotations; disable with --no_aug if undesired for KxF
        train_tfm = transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.85, 1.0), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    else:
        train_tfm = transforms.Compose([
            transforms.Resize((224,224), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    eval_tfm = transforms.Compose([
        transforms.Resize((224,224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    # ---------- label mapping (stable across resume) ----------
    label_map_path = run_dir / "label2idx.json"
    label2idx = None
    if label_map_path.exists():
        with open(label_map_path, "r") as f:
            label2idx = {k:int(v) for k,v in json.load(f).items()}

    # ---------- Data ----------
    train_ds = ManifestImageDataset(manifest, split="train", label2idx=label2idx, tfm=train_tfm)
    if label2idx is None:
        with open(label_map_path, "w") as f: json.dump(train_ds.label2idx, f, indent=2)
    val_ds   = ManifestImageDataset(manifest, split="val",  label2idx=train_ds.label2idx, tfm=eval_tfm)

    # test (optional)
    try:
        test_ds_tmp = ManifestImageDataset(manifest, split="test", label2idx=train_ds.label2idx, tfm=eval_tfm)
        has_test = len(test_ds_tmp) > 0
        test_ds = test_ds_tmp if has_test else None
    except Exception as e:
        print(f"[WARN] Could not build test split: {e}")
        test_ds, has_test = None, False

    print(f"Device: {device}")
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    print(f"[SANITY] label2idx: {train_ds.label2idx}")
    print(f"[SANITY] sizes -> train: {len(train_ds)} | val: {len(val_ds)} | test: {len(test_ds) if has_test else 0}")

    n_classes = len(train_ds.label2idx)
    class_weights = compute_class_weights(train_ds, n_classes).to(device)

    # ---------- Loaders ----------
    train_sampler = SubjectMixBatchSampler(train_ds, batch_size=bs, drop_last=False)
    train_loader  = DataLoader(train_ds, batch_sampler=train_sampler, num_workers=num_workers, pin_memory=True)
    val_loader    = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader   = DataLoader(test_ds, batch_size=bs, shuffle=False, num_workers=num_workers, pin_memory=True) if has_test else None

    print(f"Train samples: {len(train_ds)} | Batches/epoch: {len(train_loader)}")
    print(f"Val samples:   {len(val_ds)}")

    # ---------- Model / Optim / Sched ----------
    model = build_vgg16bn(n_classes, dropout_p=dropout).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smooth)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = max(1, epochs * len(train_loader) // max(1, grad_accum_steps))
    lr_lambda = cosine_with_warmup_lambda(total_steps, warmup_ratio=0.10)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    scaler = torch.amp.GradScaler('cuda', enabled=torch.cuda.is_available())
    ema = EMA(model, decay=ema_decay) if ema_decay and ema_decay>0 else None

    latest_path = run_dir / "latest.ckpt"
    best_path   = run_dir / "best.ckpt"

    # ---------- Resume if possible ----------
    start_epoch, best_f1, best_epoch, early = 1, -1.0, -1, patience
    if latest_path.exists():
        ck = torch.load(latest_path, map_location=device)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optim"])
        scheduler.load_state_dict(ck["sched"])
        start_epoch = int(ck.get("epoch", 1)) + 1
        best_f1 = float(ck.get("best_f1", -1.0))
        best_epoch = int(ck.get("best_epoch", -1))
        early = int(ck.get("early", patience))
        print(f"[RESUME] from {latest_path} @ epoch {start_epoch-1} (best_f1={best_f1:.4f} @ {best_epoch})")
    elif best_path.exists():
        # fallback: at least load best weights
        ck = torch.load(best_path, map_location=device)
        if "model" in ck: model.load_state_dict(ck["model"])
        best_f1 = float(ck.get("best_f1", -1.0))
        best_epoch = int(ck.get("epoch", -1))
        print(f"[RESUME] best weights loaded (no optimizer state). Starting from epoch 1.")

    # ---------- Train Loop ----------
    try:
        for epoch in range(start_epoch, epochs+1):
            model.train()
            running, n_seen = 0.0, 0
            optimizer.zero_grad(set_to_none=True)
            step_in_epoch = 0

            for xb, yb, _ in train_loader:
                xb = xb.to(device); yb = yb.to(device)
                with torch.amp.autocast('cuda', enabled=torch.cuda.is_available()):
                    logits = model(xb)
                    loss = criterion(logits, yb) / max(1, grad_accum_steps)

                scaler.scale(loss).backward()
                step_in_epoch += 1

                if step_in_epoch % max(1, grad_accum_steps) == 0:
                    if grad_clip and grad_clip > 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    scaler.step(optimizer); scaler.update()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    if ema is not None:
                        ema.update(model)

                running += loss.item() * yb.size(0) * max(1, grad_accum_steps)
                n_seen += yb.size(0)

            # ---- VAL (EMA weights if available) ----
            if ema is not None: ema.apply_to(model)
            val_loss, val_f1, val_acc, val_report, val_det = eval_epoch(
                model, val_loader, device, return_details=True, tta=DEFAULT_TTA_EVAL and tta_eval
            )
            if ema is not None: ema.restore(model)

            mpsa_val, mv_val, df_val = compute_subject_metrics(val_det)
            print(f"Epoch {epoch:03d} | train_loss={running/max(1,n_seen):.4f} | "
                  f"val_loss={val_loss:.4f} | val_macroF1={val_f1:.4f} | val_acc={val_acc:.4f} | "
                  f"val_meanSubjAcc={mpsa_val:.4f} | val_majorityVoteAcc={mv_val:.4f}")

            # early stopping on val macro-F1
            improved = (not math.isnan(val_f1)) and (val_f1 > best_f1)
            if improved:
                best_f1, best_epoch, early = val_f1, epoch, patience
                atomic_save({
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "best_f1": best_f1,
                    "label2idx": train_ds.label2idx,
                    "class_weights": class_weights.detach().cpu().numpy().tolist()
                }, best_path)
                with open(run_dir/"val_report.txt", "w") as f: f.write(val_report)
                df_val.to_csv(run_dir/"val_subject_metrics.csv", index=False)
            else:
                early -= 1
                if early == 0:
                    print(f"Early stopping at epoch {epoch} (best @ {best_epoch}, F1={best_f1:.4f})")
                    break

            # save LATEST checkpoint every epoch (for resume)
            atomic_save({
                "model": model.state_dict(),
                "optim": optimizer.state_dict(),
                "sched": scheduler.state_dict(),
                "epoch": epoch,
                "best_f1": best_f1,
                "best_epoch": best_epoch,
                "early": early
            }, latest_path)

        # ---- Reload best & final VAL ----
        ckpt = torch.load(best_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        if ema is not None: ema.apply_to(model)
        val_loss, val_f1, val_acc, val_report, val_det = eval_epoch(
            model, val_loader, device, return_details=True, tta=DEFAULT_TTA_EVAL and tta_eval
        )
        if ema is not None: ema.restore(model)
        mpsa_val, mv_val, df_val = compute_subject_metrics(val_det)
        with open(run_dir/"val_report.txt", "w") as f: f.write(val_report)
        df_val.to_csv(run_dir/"val_subject_metrics.csv", index=False)

        # ---- Temperature scaling on VAL (calibrated probs) ----
        scaler_t = TemperatureScaler(model).to(device)
        T = scaler_t.fit_temperature(val_loader, device)
        torch.save({
            "model": model.state_dict(),
            "temperature": T,
            "label2idx": train_ds.label2idx,
            "class_weights": class_weights.detach().cpu().numpy().tolist(),
            "best_f1": best_f1,
            "epoch": best_epoch
        }, run_dir/"best_calibrated.ckpt")

        # ---- TEST (if present; use EMA for eval too) ----
        test_acc = test_f1 = mpsa_test = mv_test = float("nan")
        if test_loader is not None:
            if ema is not None: ema.apply_to(model)
            test_loss, test_f1, test_acc, test_report, test_det = eval_epoch(
                model, test_loader, device, return_details=True, tta=DEFAULT_TTA_EVAL and tta_eval
            )
            if ema is not None: ema.restore(model)
            mpsa_test, mv_test, df_test = compute_subject_metrics(test_det)
            with open(run_dir/"test_report.txt", "w") as f: f.write(test_report)
            df_test.to_csv(run_dir/"test_subject_metrics.csv", index=False)

        # ---- Summary JSON ----
        summary = {
            "arch": "vgg16_bn",
            "best_val_macro_f1": float(best_f1),
            "best_epoch": int(best_epoch),
            "temperature": float(T),
            "val_meanSubjAcc": float(mpsa_val),
            "val_majorityVoteAcc": float(mv_val),
            "val_acc": float(val_acc),
            "lr": float(lr), "bs": int(bs), "dropout": float(dropout),
            "weight_decay": float(weight_decay), "label_smoothing": float(label_smooth),
            "tta_eval": bool(tta_eval), "augmentations": bool(use_aug),
            "ema_decay": float(ema_decay), "grad_clip": float(grad_clip),
            "grad_accum_steps": int(grad_accum_steps),
            "run_dir": str(run_dir)
        }
        if not math.isnan(test_acc):
            summary.update({
                "test_acc": float(test_acc),
                "test_macro_f1": float(test_f1),
                "test_meanSubjAcc": float(mpsa_test),
                "test_majorityVoteAcc": float(mv_test)
            })
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)

        return summary

    except KeyboardInterrupt:
        # save LATEST before exiting
        print("\n[Interrupted] saving latest checkpoint...")
        atomic_save({
            "model": model.state_dict(),
            "optim": optimizer.state_dict(),
            "sched": scheduler.state_dict(),
            "epoch": max(start_epoch, 1),
            "best_f1": best_f1,
            "best_epoch": best_epoch,
            "early": early
        }, latest_path)
        return {"error": "interrupted", "run_dir": str(run_dir)}
    except RuntimeError as e:
        msg = str(e)
        print("[ERROR]", msg)
        with open(run_dir/"error.json", "w") as f: json.dump({"error": msg}, f, indent=2)
        return {"error": msg, "run_dir": str(run_dir)}

# ---------------- Main / Auto-Sweep (RESUMABLE) ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=str, default=DEFAULT_MANIFEST)
    ap.add_argument("--outdir",   type=str, default=DEFAULT_OUTDIR)

    # Optional overrides (lists)
    ap.add_argument("--lrs", type=str, default="")      # e.g., "1e-4,5e-5"
    ap.add_argument("--bss", type=str, default="")      # e.g., "32,64"
    ap.add_argument("--dropouts", type=str, default="") # e.g., "0.3,0.5,0.6"

    # Global training knobs
    ap.add_argument("--epochs",   type=int, default=DEFAULT_EPOCHS)
    ap.add_argument("--labelsmooth", type=float, default=DEFAULT_LABELSMOOTH)
    ap.add_argument("--weight_decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    ap.add_argument("--ema_decay", type=float, default=DEFAULT_EMA_DECAY)
    ap.add_argument("--tta_eval", action="store_true", default=DEFAULT_TTA_EVAL)
    ap.add_argument("--no_aug",   action="store_true", default=(not DEFAULT_USE_AUG))
    ap.add_argument("--grad_clip", type=float, default=DEFAULT_GRAD_CLIP)
    ap.add_argument("--seed",      type=int, default=DEFAULT_SEED)
    ap.add_argument("--num_workers", type=int, default=DEFAULT_NUM_WORKERS)
    ap.add_argument("--grad_accum_steps", type=int, default=DEFAULT_GRAD_ACCUM)
    ap.add_argument("--patience",  type=int, default=DEFAULT_PATIENCE)

    # Resume controls
    ap.add_argument("--force", action="store_true", help="Delete run dir and start over for each combo")

    args = ap.parse_args()

    lr_list = parse_float_list(args.lrs, DEFAULT_SWEEP_LRS)
    bs_list = parse_int_list(args.bss,   DEFAULT_SWEEP_BATCHES)
    do_list = parse_float_list(args.dropouts, DEFAULT_SWEEP_DROPOUTS)

    Path(args.outdir).mkdir(parents=True, exist_ok=True)
    rows = []

    for (lr, bs, do) in itertools.product(lr_list, bs_list, do_list):
        rd = run_dir_for(args.outdir, lr, bs, do)
        print(f"\n===== RUN: lr={lr} | bs={bs} | dropout={do} =====")
        if (rd / "training_summary.json").exists() and not args.force:
            print(f"[skip] already finished: {rd}")
            with open(rd / "training_summary.json", "r") as f:
                rows.append(json.load(f))
            continue

        summary = run_one(
            manifest=args.manifest,
            outdir=args.outdir,
            lr=lr, bs=bs, dropout=do,
            epochs=args.epochs, seed=args.seed, num_workers=args.num_workers,
            weight_decay=args.weight_decay, label_smooth=args.labelsmooth, patience=args.patience,
            use_aug=(not args.no_aug), tta_eval=args.tta_eval,
            grad_clip=args.grad_clip, ema_decay=args.ema_decay, grad_accum_steps=args.grad_accum_steps,
            force=args.force
        )
        if isinstance(summary, dict) and "error" not in summary:
            rows.append(summary)

    # Save/merge sweep results CSV
    out_csv = Path(args.outdir) / "sweep_results.csv"
    if out_csv.exists():
        try:
            prev = pd.read_csv(out_csv)
            rows_df = pd.DataFrame(rows)
            df = pd.concat([prev, rows_df], ignore_index=True)
            df = df.drop_duplicates(subset=["run_dir"], keep="last")
        except Exception:
            df = pd.DataFrame(rows)
    else:
        df = pd.DataFrame(rows)
    if len(df) > 0:
        df.sort_values("best_val_macro_f1", ascending=False).to_csv(out_csv, index=False)
        print("Saved:", out_csv)
    else:
        print("No successful runs to summarize.")

if __name__ == "__main__":
    main()