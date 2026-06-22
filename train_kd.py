"""Knowledge-distillation trainer: distill a trained teacher into an RN18 student (RGB-D).

Examples:
  python train_kd.py --teacher-ckpt checkpoints/teacher_resnet50/best.pth  --run-name kd_from_resnet50  --batch-size 8
  python train_kd.py --teacher-ckpt checkpoints/teacher_resnet101/best.pth --run-name kd_from_resnet101 --batch-size 8

Loss = alpha * weighted-CE + (1-alpha) * T^2 * KL(student || teacher), per pixel, ignoring void.
Recipe (AMP, cosine LR, grad clip) matches train_supervised.py so the comparison is fair.
The teacher is frozen (eval, no grad); only the student trains.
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
from utils.kd import kd_total_loss
from utils.seed import set_seed


def get_input(batch):
    return batch["rgbd"] if config.USE_DEPTH else batch["rgb"]


def load_teacher(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    teacher = build_model(encoder=ckpt["encoder"]).to(device)
    teacher.load_state_dict(ckpt["model"])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    print(f"[teacher] {ckpt['encoder']} from {ckpt_path} (mIoU {ckpt.get('mIoU', '?')})")
    return teacher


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
    ap.add_argument("--teacher-ckpt", required=True)
    ap.add_argument("--student-encoder", default="resnet18")
    ap.add_argument("--epochs", type=int, default=config.EPOCHS)
    ap.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    ap.add_argument("--temperature", type=float, default=config.KD_TEMPERATURE)
    ap.add_argument("--alpha", type=float, default=config.KD_ALPHA)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--seed", type=int, default=config.SEED)
    args = ap.parse_args()

    set_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = "cuda" if torch.cuda.is_available() else "cpu"

    run_name = args.run_name or f"kd_{args.student_encoder}_T{args.temperature}_a{args.alpha}_s{args.seed}"
    ckpt_dir = config.CKPT_DIR / run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(config.LOG_DIR / run_name))

    train_ds = NYUv2(split="train")
    test_ds = NYUv2(split="test", augment=False)
    train_ld = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=config.NUM_WORKERS, pin_memory=True, drop_last=True)
    test_ld = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                         num_workers=config.NUM_WORKERS, pin_memory=True)

    teacher = load_teacher(args.teacher_ckpt, device)
    student = build_model(encoder=args.student_encoder).to(device)
    print(f"[student] U-Net + {args.student_encoder} | params={count_params(student) / 1e6:.1f}M "
          f"| T={args.temperature} alpha={args.alpha}")

    weights = compute_class_weights(NYUv2(split="train", augment=False)).to(device)
    ce = nn.CrossEntropyLoss(weight=weights, ignore_index=config.IGNORE_INDEX)
    optimizer = torch.optim.Adam(student.parameters(), lr=config.LR,
                                 weight_decay=config.WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=config.USE_AMP)

    best_miou, best_val, history = 0.0, None, []
    for epoch in range(1, args.epochs + 1):
        student.train()
        run_loss = run_hard = run_soft = 0.0
        t0 = time.time()
        for batch in train_ld:
            x = get_input(batch).to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=config.USE_AMP):
                with torch.no_grad():
                    t_logits = teacher(x)
                s_logits = student(x)
                loss, hard, soft = kd_total_loss(s_logits, t_logits, y, ce,
                                                 args.alpha, args.temperature,
                                                 config.IGNORE_INDEX)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(student.parameters(), config.GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
            run_loss += loss.item()
            run_hard += hard.item()
            run_soft += soft.item()
        n = max(len(train_ld), 1)
        scheduler.step()

        val = validate(student, test_ld, device)
        writer.add_scalar("train/loss", run_loss / n, epoch)
        writer.add_scalar("train/hard_ce", run_hard / n, epoch)
        writer.add_scalar("train/soft_kd", run_soft / n, epoch)
        writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], epoch)
        writer.add_scalar("val/mIoU", val["mIoU"], epoch)
        writer.add_scalar("val/pixel_acc", val["pixel_acc"], epoch)
        print(f"epoch {epoch:3d}/{args.epochs} | loss {run_loss / n:.3f} "
              f"(ce {run_hard / n:.3f} kd {run_soft / n:.3f}) | "
              f"mIoU {val['mIoU']:.4f} | pixAcc {val['pixel_acc']:.4f} | "
              f"{time.time() - t0:.0f}s")
        history.append({"epoch": epoch, "loss": run_loss / n, "mIoU": val["mIoU"],
                        "pixel_acc": val["pixel_acc"], "mean_acc": val["mean_acc"]})

        if val["mIoU"] > best_miou:
            best_miou, best_val = val["mIoU"], val
            torch.save({"model": student.state_dict(), "encoder": args.student_encoder,
                        "epoch": epoch, "mIoU": best_miou,
                        "in_channels": config.IN_CHANNELS,
                        "teacher_ckpt": args.teacher_ckpt,
                        "T": args.temperature, "alpha": args.alpha},
                       ckpt_dir / "best.pth")

    with open(ckpt_dir / "history.json", "w") as f:
        json.dump({"run": run_name, "student": args.student_encoder,
                   "teacher_ckpt": args.teacher_ckpt,
                   "T": args.temperature, "alpha": args.alpha,
                   "best_mIoU": best_miou,
                   "best_per_class_iou": best_val["per_class_iou"] if best_val else None,
                   "history": history}, f, indent=2)
    writer.close()
    print(f"DONE {run_name}: best mIoU {best_miou:.4f}  (ckpt: {ckpt_dir / 'best.pth'})")


if __name__ == "__main__":
    main()