"""Generate report figures + a results table from the trained checkpoints.

Evaluates each model on the NYU-40 test set once, then writes (into ./figures/):
  - results.csv             : params, FPS, mIoU, pixel-acc for every model
  - fig_tradeoff.png        : mIoU vs. model size (accuracy/efficiency trade-off)
  - fig_confusion_matrix.png: confusion matrix for the main student
  - fig_per_class_iou.png   : per-class IoU, baseline vs. KD student
  - fig_qualitative.png     : RGB | ground truth | baseline | KD predictions

Usage:  python make_figures.py
Edit the RUNS dict below so the paths match YOUR checkpoint folder names.
(pip install matplotlib --break-system-packages   if matplotlib is missing)
"""
import csv
import time
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

import config
from data.dataset import NYUv2, IMAGENET_MEAN, IMAGENET_STD
from models.segmentation import build_model, count_params
from utils.metrics import SegMetrics

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
AMP = config.USE_AMP and DEVICE == "cuda"
OUT = Path("figures")
OUT.mkdir(exist_ok=True)

# ---- which checkpoints to evaluate (EDIT to match your folder names) ----
RUNS = {
    "Teacher RN50":         "checkpoints/teacher_resnet50/best.pth",
    "Teacher RN101":        "checkpoints/teacher_resnet101/best.pth",
    "Student (baseline)":   "checkpoints/baseline_s42/best.pth",
    "Student + KD (RN50)":  "checkpoints/kd50_best_s42/best.pth",
    "Student + KD (RN101)": "checkpoints/kd101_best_s42/best.pth",
}
MAIN_STUDENT = "Student + KD (RN101)"   # used for confusion matrix + qualitative
BASELINE_KEY = "Student (baseline)"

PALETTE = np.random.default_rng(0).integers(0, 255, (config.NUM_CLASSES, 3), dtype=np.uint8)

CLASS_NAMES = ["wall", "floor", "cabinet", "bed", "chair", "sofa", "table", "door",
               "window", "bookshelf", "picture", "counter", "blinds", "desk", "shelves",
               "curtain", "dresser", "pillow", "mirror", "floor mat", "clothes", "ceiling",
               "books", "fridge", "tv", "paper", "towel", "shower curtain", "box",
               "whiteboard", "person", "night stand", "toilet", "sink", "lamp", "bathtub",
               "bag", "other struct", "other furn", "other prop"]


def load_model(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    model = build_model(encoder=ckpt["encoder"]).to(DEVICE).eval()
    model.load_state_dict(ckpt["model"])
    return model


@torch.no_grad()
def evaluate(model, loader):
    metrics = SegMetrics(config.NUM_CLASSES, config.IGNORE_INDEX)
    for batch in loader:
        x = (batch["rgbd"] if config.USE_DEPTH else batch["rgb"]).to(DEVICE)
        y = batch["label"].to(DEVICE)
        with torch.autocast("cuda", enabled=AMP):
            logits = model(x)
        metrics.update(logits.argmax(1), y)
    return metrics


@torch.no_grad()
def measure_fps(model, n=50):
    x = torch.randn(1, config.IN_CHANNELS, *config.IMG_SIZE, device=DEVICE)
    for _ in range(10):                       # warm-up
        model(x)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n):
        model(x)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    return n / (time.time() - t0)


def colorize(label):
    out = np.zeros((*label.shape, 3), dtype=np.uint8)
    for c in range(config.NUM_CLASSES):
        out[label == c] = PALETTE[c]
    return out                                 # void (255) stays black


def plot_tradeoff(results):
    plt.figure(figsize=(7, 5))
    # Custom label offsets (in points) so the closely-spaced student
    # points don't overlap. Keys are matched by substring of the model name.
    offsets = {
        "RN101":     (10,  14),   # push up-right
        "baseline":  (10, -18),   # push down-right
        "RN50":      (10,  -4),   # middle-right
        "Teacher (RN50)":  (-10, 10),
        "Teacher (RN101)": (10, -14),
    }
    for name, r in results.items():
        plt.scatter(r["params_M"], r["mIoU"], s=110, zorder=3)
        # pick the first matching offset, else a default
        dx, dy = (6, 4)
        for key, off in offsets.items():
            if key in name:
                dx, dy = off
                break
        plt.annotate(name, (r["params_M"], r["mIoU"]),
                     fontsize=8, xytext=(dx, dy), textcoords="offset points",
                     ha="left")
    plt.xlabel("Parameters (millions)")
    plt.ylabel("mIoU")
    plt.title("Accuracy vs. model size")
    plt.grid(True, alpha=0.3)
    plt.margins(0.15)          # extra room so labels aren't cut off
    plt.tight_layout()
    plt.savefig(OUT / "fig_tradeoff.png", dpi=150)
    plt.close()


def plot_confusion(cm, title):
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)   # row-normalised
    plt.figure(figsize=(8, 7))
    plt.imshow(cmn, cmap="viridis", vmin=0, vmax=1)
    plt.colorbar(label="fraction of true class")
    plt.xlabel("Predicted class")
    plt.ylabel("True class")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(OUT / "fig_confusion_matrix.png", dpi=150)
    plt.close()


def plot_per_class(iou_base, iou_kd):
    n = len(iou_base)
    x = np.arange(n)
    b = [v if v is not None else 0 for v in iou_base]
    s = [v if v is not None else 0 for v in iou_kd]
    plt.figure(figsize=(15, 5))
    plt.bar(x - 0.2, b, 0.4, label="baseline")
    plt.bar(x + 0.2, s, 0.4, label="KD student")
    names = CLASS_NAMES[:n] if len(CLASS_NAMES) >= n else [str(i) for i in range(n)]
    plt.xticks(x, names, rotation=90, fontsize=8)
    plt.ylabel("IoU")
    plt.title("Per-class IoU: baseline vs. KD student")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "fig_per_class_iou.png", dpi=150)
    plt.close()


@torch.no_grad()
def qualitative(models, dataset, n=4):
    idxs = np.linspace(0, len(dataset) - 1, n).astype(int)
    ncols = 2 + len(models)
    fig, axes = plt.subplots(n, ncols, figsize=(ncols * 2.5, n * 2.5))
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    for r, i in enumerate(idxs):
        sample = dataset[i]
        x = (sample["rgbd"] if config.USE_DEPTH else sample["rgb"]).unsqueeze(0).to(DEVICE)
        rgb = (sample["rgb"] * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
        axes[r, 0].imshow(rgb)
        axes[r, 1].imshow(colorize(sample["label"].numpy()))
        for c, (name, m) in enumerate(models.items()):
            with torch.autocast("cuda", enabled=AMP):
                pred = m(x).argmax(1)[0].cpu().numpy()
            axes[r, 2 + c].imshow(colorize(pred))
            if r == 0:
                axes[r, 2 + c].set_title(name, fontsize=8)
        if r == 0:
            axes[r, 0].set_title("RGB", fontsize=8)
            axes[r, 1].set_title("Ground truth", fontsize=8)
    for ax in axes.ravel():
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(OUT / "fig_qualitative.png", dpi=150)
    plt.close()


def main():
    test_ds = NYUv2(split="test", augment=False)
    test_ld = DataLoader(test_ds, batch_size=config.BATCH_SIZE, shuffle=False,
                         num_workers=config.NUM_WORKERS)

    results, cms, per_class, models = {}, {}, {}, {}
    for name, path in RUNS.items():
        if not Path(path).exists():
            print(f"[skip] {name}: {path} not found")
            continue
        model = load_model(path)
        metrics = evaluate(model, test_ld)
        comp = metrics.compute()
        results[name] = {"params_M": count_params(model) / 1e6,
                         "fps": measure_fps(model),
                         "mIoU": comp["mIoU"], "pixel_acc": comp["pixel_acc"]}
        cms[name] = metrics.cm.copy()
        per_class[name] = comp["per_class_iou"]
        models[name] = model
        print(f"{name:24s} params {results[name]['params_M']:5.1f}M  "
              f"FPS {results[name]['fps']:6.1f}  mIoU {comp['mIoU']:.4f}  "
              f"pixAcc {comp['pixel_acc']:.4f}")

    with open(OUT / "results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "params_M", "fps", "mIoU", "pixel_acc"])
        for name, r in results.items():
            w.writerow([name, f"{r['params_M']:.2f}", f"{r['fps']:.1f}",
                        f"{r['mIoU']:.4f}", f"{r['pixel_acc']:.4f}"])

    if results:
        plot_tradeoff(results)
    if MAIN_STUDENT in cms:
        plot_confusion(cms[MAIN_STUDENT], f"Confusion matrix — {MAIN_STUDENT}")
    if BASELINE_KEY in per_class and MAIN_STUDENT in per_class:
        plot_per_class(per_class[BASELINE_KEY], per_class[MAIN_STUDENT])
    qual = {k: models[k] for k in [BASELINE_KEY, MAIN_STUDENT] if k in models}
    if qual:
        qualitative(qual, test_ds)

    print(f"\nSaved results.csv + figures to {OUT}/")


if __name__ == "__main__":
    main()