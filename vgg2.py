# vgg2.py
# VGG16-BN training with pretrained ON by default, safe head warmup,
# cosine+warmup (single scheduler), AMP, focal+LS (optional), early stopping,
# temperature scaling, and robust subject-level evaluation with TTA.

import os, json, math, time, argparse, random, shutil
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, BatchSampler
from torchvision import transforms, models
from sklearn.metrics import f1_score, accuracy_score, balanced_accuracy_score, classification_report

# ===================== DEFAULT PATHS =====================
DEFAULT_MANIFEST = "/home/user/siraj/Project (2)-001/Project/features/final_dataset_224/FINAL_manifest.csv"
DEFAULT_OUTDIR   = "/home/user/siraj/Project (2)-001/Project/vgg16bn_bal1"
# ========================================================

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# ---------------- Dataset & Sampler ----------------
class ManifestImageDataset(Dataset):
    """
    CSV must have: image_path, subject, label, split E {train,val,test}
    """
    def __init__(self, manifest_csv, split, label2idx=None, tfm=None):
        df = pd.read_csv(manifest_csv)
        df = df[df["split"].str.lower()==split.lower()].reset_index(drop=True)
        if label2idx is None:
            classes = sorted(df["label"].unique().tolist())
            self.label2idx = {str(c): i for i,c in enumerate(classes)}
        else:
            self.label2idx = label2idx
        self.items = [
            {"path": str(r["image_path"]),
             "label": self.label2idx.get(str(r["label"])),
             "subject": str(r["subject"])}
            for _, r in df.iterrows()
        ]
        # drop rows whose label isn't in train label2idx
        self.items = [it for it in self.items if it["label"] is not None]
        self.tfm = tfm

    def __len__(self): return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        img = Image.open(it["path"]).convert("RGB")
        if self.tfm: img = self.tfm(img)
        return img, it["label"], it["subject"]

class SubjectMixBatchSampler(BatchSampler):
    """Mix subjects within a batch (helps reduce subject dominance). Reshuffles each epoch."""
    def __init__(self, dataset: ManifestImageDataset, batch_size: int, drop_last: bool=False):
        self.batch_size = batch_size; self.drop_last = drop_last
        groups = defaultdict(list)
        for idx, it in enumerate(dataset.items):
            groups[it["subject"]].append(idx)
        # keep a fixed copy; per-epoch shuffling happens in __iter__
        self.groups = {s: ixs[:] for s, ixs in groups.items()}
        self.subjects = list(self.groups.keys())

    def __iter__(self):
        # fresh local copy + reshuffle per epoch
        local = {s: ixs[:] for s, ixs in self.groups.items()}
        active = [s for s in self.subjects if len(local[s]) > 0]
        for s in active:
            random.shuffle(local[s])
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
        return (total // self.batch_size) if self.drop_last else ((total + self.batch_size - 1)//self.batch_size)

# ---------------- Model & Utils ----------------
def build_vgg16bn(num_classes: int, pretrained: bool=True):
    if pretrained:
        m = models.vgg16_bn(weights=models.VGG16_BN_Weights.IMAGENET1K_V1)
    else:
        m = models.vgg16_bn(weights=None)
    last_in = m.classifier[-1].in_features
    m.classifier[-1] = nn.Linear(last_in, num_classes)
    return m

def compute_class_weights(ds: ManifestImageDataset, n_classes: int) -> torch.Tensor:
    counts = np.zeros(n_classes, dtype=np.float64)
    # faster: use labels from items instead of loading images
    for it in ds.items:
        counts[it["label"]] += 1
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
        return 0.5*(1.0 + math.cos(math.pi*progress))
    return fn

# ---- Weighted Focal (optional) ----
class WeightedFocalLoss(nn.Module):
    def __init__(self, weight: torch.Tensor|None=None, gamma: float=1.5, label_smoothing: float=0.05):
        super().__init__()
        self.weight = weight
        self.gamma = gamma
        self.eps = label_smoothing
    def forward(self, logits, target):
        C = logits.size(1)
        with torch.no_grad():
            true = torch.zeros_like(logits)
            true.fill_(self.eps / (C - 1))
            true.scatter_(1, target.unsqueeze(1), 1.0 - self.eps)
        logp = F.log_softmax(logits, dim=1)
        p = logp.exp()
        ce = -(true * logp).sum(dim=1)
        pt = p.gather(1, target.unsqueeze(1)).squeeze(1).clamp_(1e-6, 1-1e-6)
        focal = (1 - pt).pow(self.gamma)
        if self.weight is not None:
            w = self.weight.to(logits.device)[target]
            loss = focal * ce * w
        else:
            loss = focal * ce
        return loss.mean()

# ---- Temperature scaling ----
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
        logits = torch.cat(logits_list).to(device)
        ys = torch.cat(ys_list).to(device)
        def closure():
            opt.zero_grad()
            loss = nll(logits / self.temperature, ys)
            loss.backward(); return loss
        opt.step(closure)
        return float(self.temperature.item())

# ---------------- Eval helpers ----------------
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
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    acc = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, digits=4, zero_division=0)
    return total/n, macro_f1, acc, report

@torch.no_grad()
def get_window_predictions(model, loader, device, temperature=1.0, tta_scales=None):
    all_probs, all_labels, all_subjects = [], [], []
    use_tta = bool(tta_scales)
    for xb, yb, subjects in loader:
        xb = xb.to(device)
        if use_tta:
            outs = []
            for s in tta_scales:
                xrs = F.interpolate(xb, size=(s, s), mode='bicubic', align_corners=False)
                outs.append(model(xrs))
            logits = torch.stack(outs, 0).mean(0)
        else:
            logits = model(xb)
        probs = F.softmax(logits / temperature, dim=1)
        all_probs.append(probs.cpu().numpy())
        all_labels.extend(yb.numpy())
        all_subjects.extend(subjects)
    df = pd.DataFrame({'subject': all_subjects, 'true_label': all_labels})
    P = np.concatenate(all_probs)
    prob_df = pd.DataFrame(P, columns=[f'prob_{i}' for i in range(P.shape[1])])
    df["max_prob"] = P.max(axis=1)
    return pd.concat([df, prob_df], axis=1)

def _entropy(p, eps=1e-12):
    p = np.clip(p, eps, 1.0)
    h = -(p * np.log(p)).sum(axis=1)
    return h / np.log(p.shape[1])

def aggregate_subject(
    window_df: pd.DataFrame,
    mode: str = "trim_entropy",
    conf_thresh: float = 0.0,
    trim_frac: float = 0.2,
    min_win: int = 6,
    tau2: float | None = None,
):
    df = window_df.copy()
    prob_cols = [c for c in df.columns if c.startswith("prob_")]
    n_classes = len(prob_cols)

    recs = []
    for subj, sub in df.groupby("subject"):
        sub = sub.sort_values("max_prob", ascending=False)
        if conf_thresh > 0.0:
            sf = sub[sub["max_prob"] >= conf_thresh]
            if len(sf) >= min_win:
                sub = sf
        if len(sub) < min_win and len(sub) > 0:
            sub = sub.head(min_win)

        P = sub[prob_cols].values
        true_lbl_mode = np.bincount(sub["true_label"].astype(int).values).argmax()

        if mode == "vote":
            preds = P.argmax(axis=1)
            vote = np.bincount(preds, minlength=n_classes).argmax()
            agg = P.mean(axis=0); pred = vote
        elif mode == "max":
            agg = P.max(axis=0); pred = agg.argmax()
        elif mode == "trim":
            k = int(np.floor(len(P) * (1.0 - trim_frac))); k = max(1, k)
            Pk = P[:k]; agg = Pk.mean(axis=0); pred = agg.argmax()
        elif mode == "trim_entropy":
            k = int(np.floor(len(P) * (1.0 - trim_frac))); k = max(1, k)
            Pk = P[:k]
            ent = _entropy(Pk); w = 1.0 - ent; w = w / (w.sum() + 1e-8)
            agg = (Pk * w[:, None]).sum(axis=0); pred = agg.argmax()
        else:  # mean
            agg = P.mean(axis=0); pred = agg.argmax()

        # Optional override for class index 2 (disable by passing tau2=None)
        if tau2 is not None and 2 < n_classes:
            if agg[2] > tau2:
                pred = 2

        row = {"subject": subj, "true_label": int(true_lbl_mode), "pred_label": int(pred), "n_windows": int(len(sub))}
        for i in range(n_classes):
            row[f"prob_{i}"] = float(agg[i])
        recs.append(row)

    return pd.DataFrame.from_records(recs)

# ---------------- Train ----------------
def main():
    ap = argparse.ArgumentParser()

    # paths
    ap.add_argument("--manifest", type=str, default=DEFAULT_MANIFEST)
    ap.add_argument("--outdir",   type=str, default=DEFAULT_OUTDIR)

    # training
    ap.add_argument("--epochs",   type=int, default=40)
    ap.add_argument("--bs",       type=int, default=64)
    ap.add_argument("--seed",     type=int, default=1337)
    ap.add_argument("--lr",       type=float, default=1e-3)    # <- bumped default
    ap.add_argument("--wd",       type=float, default=1e-5)
    ap.add_argument("--labelsmooth", type=float, default=0.0)    # <- default off for stability
    ap.add_argument("--use_focal", action="store_true")
    ap.add_argument("--focal_gamma", type=float, default=1.5)
    ap.add_argument("--warmup_ratio", type=float, default=0.10)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--select_by", type=str, default="macro_f1",
                     choices=["macro_f1","accuracy","loss"])

    # pretrained defaults to True (toggle off with --no_pretrained)
    ap.add_argument("--pretrained", dest="pretrained", action="store_true")
    ap.add_argument("--no_pretrained", dest="pretrained", action="store_false")
    ap.set_defaults(pretrained=True)

    # head warmup + backbone LR
    ap.add_argument("--head_epochs", type=int, default=1)      # <- shorter warmup
    ap.add_argument("--backbone_lr_mult", type=float, default=0.05) # <- gentler backbone LR

    # subject-level eval
    ap.add_argument("--agg", type=str, default="trim_entropy",
                     choices=["mean","max","vote","trim","trim_entropy"])
    ap.add_argument("--conf_thresh", type=float, default=0.60)
    ap.add_argument("--trim_frac", type=float, default=0.30)
    ap.add_argument("--min_win", type=int, default=6)
    ap.add_argument("--tau2", type=float, default=0.40)      # pass -1 to disable
    ap.add_argument("--tta_scales", type=str, default="200,224,256")
    ap.add_argument("--save_csv", action="store_true")

    args = ap.parse_args()
    set_seed(args.seed)

    # If training from scratch, disable head warmup (it hurts)
    if not args.pretrained and args.head_epochs > 0:
        print("[INFO] Disabling head warm-up because pretrained=False.")
        args.head_epochs = 0

    # Run dir
    stamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.outdir) / f"vgg16bn_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.manifest, run_dir/"manifest_used.csv")

    with open(run_dir/"hyperparams.json", "w") as f:
        json.dump({
            "epochs": args.epochs, "bs": args.bs, "seed": args.seed,
            "lr": args.lr, "weight_decay": args.wd, "label_smoothing": args.labelsmooth,
            "warmup_ratio": args.warmup_ratio, "patience": args.patience,
            "select_by": args.select_by, "pretrained": args.pretrained,
            "head_epochs": args.head_epochs, "backbone_lr_mult": args.backbone_lr_mult,
            "use_focal": args.use_focal, "focal_gamma": args.focal_gamma,
            "agg": args.agg, "conf_thresh": args.conf_thresh, "trim_frac": args.trim_frac,
            "min_win": args.min_win, "tau2": args.tau2,
            "tta_scales": args.tta_scales
        }, f, indent=2)

    # Device
    use_amp = torch.cuda.is_available()
    device = torch.device("cuda" if use_amp else "cpu")
    print("Device:", device)
    if use_amp: print("GPU:", torch.cuda.get_device_name(0))

    # TFMs (stronger training augmentation)
    train_tfm = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_tfm = transforms.Compose([
        transforms.Resize((224,224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    # Data
    train_ds = ManifestImageDataset(args.manifest, split="train", tfm=train_tfm)
    val_ds   = ManifestImageDataset(args.manifest, split="val",   label2idx=train_ds.label2idx, tfm=eval_tfm)
    try:
        test_ds = ManifestImageDataset(args.manifest, split="test", label2idx=train_ds.label2idx, tfm=eval_tfm)
        has_test = len(test_ds) > 0
    except Exception:
        test_ds = None; has_test = False

    with open(run_dir/"label2idx.json", "w") as f:
        json.dump(train_ds.label2idx, f, indent=2)

    # ---- Split/class sanity logs
    def split_stats(ds, name):
        labs = [it["label"] for it in ds.items]
        uniq = sorted(set(labs))
        counts = {int(i): int((np.array(labs)==i).sum()) for i in uniq}
        print(f"[{name}] n={len(ds)} | classes={uniq} | counts={counts}")

    split_stats(train_ds, "train")
    split_stats(val_ds,   "val")
    if has_test: split_stats(test_ds, "test")

    n_classes = len(train_ds.label2idx)
    class_weights = compute_class_weights(train_ds, n_classes).to(device)

    # Loaders
    train_sampler = SubjectMixBatchSampler(train_ds, batch_size=args.bs, drop_last=False)
    train_loader  = DataLoader(train_ds, batch_sampler=train_sampler, num_workers=args.num_workers, pin_memory=True)
    val_loader    = DataLoader(val_ds, batch_size=args.bs, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    test_loader   = DataLoader(test_ds, batch_size=args.bs, shuffle=False, num_workers=args.num_workers, pin_memory=True) if has_test else None

    print(f"Train samples: {len(train_ds)} | Batches/epoch: {len(train_loader)}")
    print(f"Val samples:   {len(val_ds)}")
    model = build_vgg16bn(n_classes, pretrained=args.pretrained).to(device)
    print(f"Trainable params: {count_params(model)/1e6:.1f} M")

    # Param groups: keep fixed indices [0]=head, [1]=backbone
    head_params = list(model.classifier.parameters())
    backbone_params = [p for n,p in model.named_parameters() if not n.startswith("classifier.")]

    # Initial LRs for groups (backbone 0 during warmup else scaled)
    backbone_initial_lr = 0.0 if args.head_epochs > 0 else args.lr * args.backbone_lr_mult
    optimizer = torch.optim.AdamW([
        {"params": head_params,      "lr": args.lr,                "weight_decay": args.wd},
        {"params": backbone_params, "lr": backbone_initial_lr,   "weight_decay": args.wd},
    ])

    total_steps = max(1, args.epochs * len(train_loader))
    lr_lambda = cosine_with_warmup_lambda(total_steps, args.warmup_ratio)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    # Criterion
    if args.use_focal:
        criterion = WeightedFocalLoss(weight=class_weights, gamma=args.focal_gamma, label_smoothing=args.labelsmooth)
    else:
        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.labelsmooth)

    # Freeze backbone if warming up
    def set_backbone_trainable(flag: bool):
        for n, p in model.named_parameters():
            if n.startswith("classifier."):
                p.requires_grad = True
            else:
                p.requires_grad = flag

    if args.head_epochs > 0:
        set_backbone_trainable(False)

    # Train
    best_metric, best_epoch = None, -1
    patience = args.patience

    def is_better(new_loss, new_f1, new_acc, best):
        if best is None: return True
        if args.select_by == "loss":
            return new_loss < best
        elif args.select_by == "accuracy":
            return new_acc > best
        else:
            return new_f1 > best

    step_idx = 0
    for epoch in range(1, args.epochs+1):
        # End head warmup -> unfreeze backbone & raise its base LR safely (no new scheduler/optimizer)
        if epoch == args.head_epochs + 1 and args.head_epochs > 0:
            set_backbone_trainable(True)
            # Update both the optimizer group's LR and scheduler's base LR
            optimizer.param_groups[1]["lr"] = args.lr * args.backbone_lr_mult
            if hasattr(scheduler, "base_lrs") and len(scheduler.base_lrs) >= 2:
                scheduler.base_lrs[1] = args.lr * args.backbone_lr_mult
            print(f"[INFO] Warm-up over. Backbone unfrozen. Backbone base LR set to {args.lr*args.backbone_lr_mult:g}")

        model.train()
        running, n_seen = 0.0, 0
        for xb, yb, _ in train_loader:
            xb = xb.to(device); yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=use_amp):
                logits = model(xb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            if args.grad_clip and args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer); scaler.update()
            scheduler.step(); step_idx += 1

            # periodic LR log
            if step_idx % 200 == 0:
                h_lr = optimizer.param_groups[0]['lr']
                b_lr = optimizer.param_groups[1]['lr']
                print(f"[step {step_idx}] head_lr={h_lr:.2e} backbone_lr={b_lr:.2e}")

            running += loss.item() * yb.size(0); n_seen += yb.size(0)

        val_loss, val_f1, val_acc, val_report = eval_epoch(model, val_loader, device)
        print(f"Epoch {epoch:03d} | train_loss={running/n_seen:.4f} | val_loss={val_loss:.4f} | val_macroF1={val_f1:.4f} | val_acc={val_acc:.4f}")

        curr_metric = {"loss": val_loss, "macro_f1": val_f1, "accuracy": val_acc}[args.select_by]
        if is_better(val_loss, val_f1, val_acc, best_metric):
            best_metric, best_epoch, patience = curr_metric, epoch, args.patience
            torch.save({
                "model": model.state_dict(),
                "epoch": epoch,
                "best_metric": best_metric,
                "select_by": args.select_by,
                "label2idx": train_ds.label2idx,
                "class_weights": class_weights.detach().cpu().numpy().tolist()
            }, run_dir/"best.ckpt")
            with open(run_dir/"val_report.txt", "w") as f: f.write(val_report)
        else:
            patience -= 1
            if patience == 0:
                print(f"Early stopping at epoch {epoch} (best @ {best_epoch}, {args.select_by}={best_metric:.4f})")
                break

    # Reload best & final val
    ckpt = torch.load(run_dir/"best.ckpt", map_location="cpu")
    model.load_state_dict(ckpt["model"])
    val_loss, val_f1, val_acc, val_report = eval_epoch(model, val_loader, device)
    print(f"\n[Best model re-eval] VAL acc={val_acc:.4f} | macro-F1={val_f1:.4f}")

    # Temperature scaling
    scaler_t = TemperatureScaler(model).to(device)
    T = scaler_t.fit_temperature(val_loader, device)
    print(f"[Calibration] learned temperature T = {T:.3f}")
    torch.save({
        "model": model.state_dict(),
        "temperature": T,
        "label2idx": train_ds.label2idx,
        "class_weights": class_weights.detach().cpu().numpy().tolist(),
        "best_metric": best_metric,
        "select_by": args.select_by,
        "epoch": best_epoch
    }, run_dir/"best_calibrated.ckpt")

    # ---------- Subject-level eval (VAL & TEST) ----------
    def run_subject_eval(split_name, ds, loader):
        print(f"\n---------------------------- SUBJECT-LEVEL ({split_name}) ----------------------------")
        tta_scales = [int(x) for x in args.tta_scales.split(",")] if args.tta_scales else []
        # make tau2 optional via CLI: pass -1 to disable
        tau2_opt = args.tau2 if (args.tau2 is None or args.tau2 >= 0) else None

        win_df = get_window_predictions(model, loader, device, temperature=T, tta_scales=tta_scales)
        # window-level quick report
        w_true = win_df["true_label"].values
        w_pred = win_df.filter(like="prob_").values.argmax(axis=1)
        w_acc  = accuracy_score(w_true, w_pred)
        w_f1   = f1_score(w_true, w_pred, average="macro", zero_division=0)
        print(f"Windows: {len(win_df)} | Acc: {w_acc:.4f} | Macro-F1: {w_f1:.4f}")

        subj_df = aggregate_subject(win_df, mode=args.agg, conf_thresh=args.conf_thresh,
                                    trim_frac=args.trim_frac, min_win=args.min_win, tau2=tau2_opt)
        s_true = subj_df["true_label"].values
        s_pred = subj_df["pred_label"].values
        s_acc  = accuracy_score(s_true, s_pred)
        s_f1   = f1_score(s_true, s_pred, average="macro", zero_division=0)
        s_bal  = balanced_accuracy_score(s_true, s_pred)
        idx2label = {i: lbl for lbl, i in train_ds.label2idx.items()}
        rep = classification_report(s_true, s_pred,
                                     target_names=[idx2label[i] for i in range(len(idx2label))],
                                     digits=4, zero_division=0)
        print(f"Subjects: {len(subj_df)} | Acc: {s_acc:.4f} | Macro-F1: {s_f1:.4f} | Balanced-Acc: {s_bal:.4f}")
        print(rep)

        if args.save_csv:
            win_path  = run_dir / f"window_preds_{split_name}.csv"
            subj_path = run_dir / f"subject_preds_{split_name}_{args.agg}.csv"
            win_df.to_csv(win_path, index=False)
            subj_df.to_csv(subj_path, index=False)
            print(f"💾 saved per-window -> {win_path}")
            print(f"💾 saved per-subject -> {subj_path}")

    run_subject_eval("val",  val_ds,  val_loader)
    if has_test:
        run_subject_eval("test", test_ds, test_loader)

    # Optional window-level test summary
    if has_test:
        test_loss, test_f1, test_acc, _ = eval_epoch(model, test_loader, device)
        print(f"[Best model] TEST acc: {test_acc:.4f} | macro-F1: {test_f1:.4f}")

    with open(run_dir/"training_summary.json", "w") as f:
        json.dump({
            "arch": "vgg16_bn",
            "best_metric": best_metric,
            "select_by": args.select_by,
            "best_epoch": best_epoch,
            "temperature": T
        }, f, indent=2)

if __name__ == "__main__":
    main()