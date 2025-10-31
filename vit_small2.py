# src/09d_train_vit_s16_224.py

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
from torchvision import transforms
from sklearn.metrics import f1_score, accuracy_score, classification_report

import timm  # Vision Transformers

# -------------------------
# Dataset
# -------------------------
class ImageDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row['path']).convert("RGB")
        if self.transform:
            img = self.transform(img)
        label = row['label']
        return img, label


# -------------------------
# Model Builder
# -------------------------
def build_vit_s16(num_classes: int, in_chans: int = 3, drop_path: float = 0.10):
    """ViT Small / Patch16 / 224 (ImageNet pretrain)."""
    try:
        model = timm.create_model(
            'vit_small_patch16_224',
            pretrained=True,
            num_classes=num_classes,
            in_chans=in_chans,
            drop_path_rate=drop_path
        )
        print("✅ Loaded pretrained weights from timm/huggingface.")
    except Exception as e:
        print(f"⚠️ Warning: Could not load pretrained weights ({e}). Using random initialization.")
        model = timm.create_model(
            'vit_small_patch16_224',
            pretrained=False,
            num_classes=num_classes,
            in_chans=in_chans,
            drop_path_rate=drop_path
        )
    return model


# -------------------------
# Training Utilities
# -------------------------
def train_one_epoch(model, dataloader, optimizer, device, criterion):
    model.train()
    total_loss, total_correct, total_samples = 0, 0, 0

    for imgs, labels in dataloader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * imgs.size(0)
        preds = outputs.argmax(1)
        total_correct += (preds == labels).sum().item()
        total_samples += imgs.size(0)

    return total_loss / total_samples, total_correct / total_samples


def evaluate(model, dataloader, device, criterion):
    model.eval()
    total_loss, total_correct, total_samples = 0, 0, 0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for imgs, labels in dataloader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * imgs.size(0)
            preds = outputs.argmax(1)
            total_correct += (preds == labels).sum().item()
            total_samples += imgs.size(0)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    f1 = f1_score(all_labels, all_preds, average='macro')
    return total_loss / total_samples, total_correct / total_samples, f1


# -------------------------
# Main
# -------------------------
def main(args):
    # Reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Example CSV format: path,label,split
    df = pd.read_csv(args.csv)
    num_classes = df['label'].nunique()

    train_df = df[df['split'] == 'train']
    val_df = df[df['split'] == 'val']

    transform_train = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])
    transform_val = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    train_ds = ImageDataset(train_df, transform_train)
    val_ds = ImageDataset(val_df, transform_val)

    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4)

    model = build_vit_s16(num_classes=num_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    best_acc = 0
    for epoch in range(args.epochs):
        train_loss, train_acc = train_one_epoch(model, train_dl, optimizer, device, criterion)
        val_loss, val_acc, val_f1 = evaluate(model, val_dl, device, criterion)

        print(f"Epoch {epoch+1}/{args.epochs} | "
              f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, F1: {val_f1:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), args.out)
            print(f"💾 Saved best model with acc={best_acc:.4f}")


# -------------------------
# Entry
# -------------------------
if __name__ == "__main__":
    class Args:
        # 👇 Set your defaults here
        csv = "/home/user/siraj/Project (2)-001/Project/features/images_rgb/manifest_224_balanced_smote.csv"
        out = "vit_s16_best.pth"
        batch_size = 32
        lr = 3e-4
        epochs = 10

    args = Args()
    main(args)
