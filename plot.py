import matplotlib
matplotlib.use("Agg")   # for servers without GUI

import matplotlib.pyplot as plt

# Your results dict
results = {
    "LightCNN": {"macroF1":0.8487,"balAcc":0.8222,"ECE":0.2362,
                 "AUROC":{"AD":0.9167,"CN":0.8444,"FTD":0.9697}},
    "ResNet18": {"macroF1":0.7190,"balAcc":0.7111,"ECE":0.2519,
                 "AUROC":{"AD":0.9583,"CN":0.9556,"FTD":0.9394}},
    "ResNet34(aug)": {"macroF1":0.4722,"balAcc":0.5333,"ECE":0.3203,
                      "AUROC":{"AD":1.0,"CN":0.9333,"FTD":0.9697}},
    "VGG16BN": {"macroF1":0.7141,"balAcc":0.7222,"ECE":0.3119,
                "AUROC":{"AD":1.0,"CN":0.8667,"FTD":0.6061}},
    "ViT-S16": {"macroF1":0.6556,"balAcc":0.6667,"ECE":0.2821,
                "AUROC":{"AD":0.9583,"CN":0.9556,"FTD":0.6364}},
}

# Extract model names
models = list(results.keys())

# ---- Plot Macro F1 ----
plt.figure(figsize=(8,5))
plt.bar(models, [results[m]["macroF1"] for m in models], color="steelblue")
plt.ylabel("Macro F1")
plt.title("Macro F1 across models")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig("macroF1.png")
plt.close()

# ---- Plot Balanced Accuracy ----
plt.figure(figsize=(8,5))
plt.bar(models, [results[m]["balAcc"] for m in models], color="seagreen")
plt.ylabel("Balanced Accuracy")
plt.title("Balanced Accuracy across models")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig("balAcc.png")
plt.close()

# ---- Plot ECE ----
plt.figure(figsize=(8,5))
plt.bar(models, [results[m]["ECE"] for m in models], color="darkorange")
plt.ylabel("ECE (Expected Calibration Error)")
plt.title("ECE across models")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig("ece.png")
plt.close()

# ---- Plot AUROC per class ----
classes = ["AD", "CN", "FTD"]
for cls in classes:
    plt.figure(figsize=(8,5))
    plt.bar(models, [results[m]["AUROC"][cls] for m in models], color="mediumpurple")
    plt.ylabel(f"AUROC ({cls})")
    plt.title(f"AUROC for {cls} across models")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(f"auroc_{cls}.png")
    plt.close()

print("✅ Saved plots: macroF1.png, balAcc.png, ece.png, auroc_AD.png, auroc_CN.png, auroc_FTD.png")
