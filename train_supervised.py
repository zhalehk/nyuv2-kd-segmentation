"""Supervised trainer for the RGB-D U-Net segmentation models.

Used for:
  - the teachers          : python train_supervised.py --encoder resnet50  --batch-size 4
                            python train_supervised.py --encoder resnet101 --batch-size 2
  - the student baseline  : python train_supervised.py --encoder resnet18  --batch-size 8 --run-name student_baseline

Loss = weighted cross-entropy (median-frequency), ignoring void.
Mixed precision (AMP) is on. Best checkpoint is saved by validation mIoU.
Logs to TensorBoard (tensorboard --logdir logs) and writes a history.json artifact.
"""
import argparse
import json
import time

import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter

import config
from data.dataset import NYUv2
from models.segmentation import build_model, count_params
from utils.metrics import SegMetrics
from utils.class_weights import compute_class_weights
from utils.seed import set_seed


def get_input(batch):
    """4-channel RGB-D if depth is enabled, else 3-channel RGB."""
    return batch["rgbd"] if config.USE_DEPTH else batch["rgb"]


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    metrics = SegMetrics(config.NUM_CLASSES, config.IGNORE_INDEX)
    for batch in loader:
        x = get_input(batch).to(device, non_blocking=True)
        y = batch["label"].to(device, non_blocking=True)
        with torch.autocast("cuda", enabled=config.USE_AMP):
            logits = model(x)
        metrics.update(logits.argmax(1), y)
    return metrics.compute()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="resnet50",
                    choices=["resnet18", "resnet50", "resnet101"])
    ap.add_argument("--epochs", type=int, default=config.EPOCHS)
    ap.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--seed", type=int, default=config.SEED)
    args = ap.parse_args()

    set_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = "cuda" if torch.cuda.is_available() else "cpu"

    run_name = args.run_name or f"{args.encoder}_s{args.seed}"
    ckpt_dir = config.CKPT_DIR / run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(config.LOG_DIR / run_name))

    # ---- data ----
    train_ds = NYUv2(split="train")
    test_ds = NYUv2(split="test", augment=False)
    train_ld = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=config.NUM_WORKERS, pin_memory=True, drop_last=True)
    test_ld = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                         num_workers=config.NUM_WORKERS, pin_memory=True)

    # ---- model ----
    model = build_model(encoder=args.encoder).to(device)
    print(f"[model] U-Net + {args.encoder} | in_channels={config.IN_CHANNELS} | "
          f"params={count_params(model) / 1e6:.1f}M")

    # ---- loss / optim / amp ----
    weights = compute_class_weights(NYUv2(split="train", augment=False)).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights, ignore_index=config.IGNORE_INDEX)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LR,
                                 weight_decay=config.WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=config.USE_AMP)

    best_miou, best_val, history = 0.0, None, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        running, t0 = 0.0, time.time()
        for batch in train_ld:
            x = get_input(batch).to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=config.USE_AMP):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
            running += loss.item()
        train_loss = running / max(len(train_ld), 1)
        scheduler.step()

        val = validate(model, test_ld, device)
        writer.add_scalar("train/loss", train_loss, epoch)
        writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], epoch)
        writer.add_scalar("val/mIoU", val["mIoU"], epoch)
        writer.add_scalar("val/pixel_acc", val["pixel_acc"], epoch)
        print(f"epoch {epoch:3d}/{args.epochs} | loss {train_loss:.3f} | "
              f"mIoU {val['mIoU']:.4f} | pixAcc {val['pixel_acc']:.4f} | "
              f"{time.time() - t0:.0f}s")
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "mIoU": val["mIoU"], "pixel_acc": val["pixel_acc"],
                        "mean_acc": val["mean_acc"]})

        if val["mIoU"] > best_miou:
            best_miou, best_val = val["mIoU"], val
            torch.save({"model": model.state_dict(), "encoder": args.encoder,
                        "epoch": epoch, "mIoU": best_miou,
                        "in_channels": config.IN_CHANNELS},
                       ckpt_dir / "best.pth")

    with open(ckpt_dir / "history.json", "w") as f:
        json.dump({"run": run_name, "encoder": args.encoder,
                   "best_mIoU": best_miou,
                   "params_M": count_params(model) / 1e6,
                   "best_per_class_iou": best_val["per_class_iou"] if best_val else None,
                   "history": history}, f, indent=2)
    writer.close()
    print(f"DONE {run_name}: best mIoU {best_miou:.4f}  (ckpt: {ckpt_dir / 'best.pth'})")


if __name__ == "__main__":
    main()