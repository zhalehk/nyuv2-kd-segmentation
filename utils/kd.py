"""Response-based knowledge-distillation loss for semantic segmentation.

Per-pixel soft-target distillation (Hinton et al.), applied densely over the image:

    L = alpha * weighted_CE(student, gt)
      + (1 - alpha) * T^2 * KL( softmax(student/T) || softmax(teacher/T) )

The KL term is averaged over valid (non-void) pixels, matching the CE term. The T^2
factor keeps the soft-loss gradient magnitude comparable as temperature changes.
"""
import torch
import torch.nn.functional as F


def kd_soft_loss(student_logits, teacher_logits, labels, temperature, ignore_index):
    """T^2-scaled KL divergence between softened student/teacher, over valid pixels."""
    T = temperature
    valid = labels != ignore_index                          # [B,H,W]
    s_logp = F.log_softmax(student_logits / T, dim=1)        # [B,C,H,W]
    t_prob = F.softmax(teacher_logits / T, dim=1)            # [B,C,H,W]
    kl = F.kl_div(s_logp, t_prob, reduction="none").sum(1)   # [B,H,W] per-pixel KL
    kl = kl[valid]
    if kl.numel() == 0:
        return student_logits.new_tensor(0.0)
    return (T * T) * kl.mean()


def kd_total_loss(student_logits, teacher_logits, labels, ce_criterion,
                  alpha, temperature, ignore_index):
    """Combined hard (weighted-CE) + soft (KD) loss. Returns (total, hard, soft)."""
    hard = ce_criterion(student_logits, labels)
    soft = kd_soft_loss(student_logits, teacher_logits, labels, temperature, ignore_index)
    total = alpha * hard + (1.0 - alpha) * soft
    return total, hard, soft
