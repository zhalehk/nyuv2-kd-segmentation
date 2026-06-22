"""Segmentation metrics built on a running confusion matrix.

Gives everything the report needs: mIoU (headline), pixel accuracy, mean (per-class)
accuracy, and per-class IoU. The full confusion matrix is kept so you can also plot it.
Void pixels (IGNORE_INDEX) are excluded.
"""
import numpy as np
import torch


class SegMetrics:
    def __init__(self, num_classes, ignore_index=255):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.reset()

    def reset(self):
        self.cm = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)

    @torch.no_grad()
    def update(self, preds, labels):
        # preds, labels: [B, H, W] integer class ids
        preds = preds.flatten().cpu().numpy()
        labels = labels.flatten().cpu().numpy()
        keep = labels != self.ignore_index
        preds, labels = preds[keep], labels[keep]
        idx = labels * self.num_classes + preds        # rows = gt, cols = pred
        self.cm += np.bincount(idx, minlength=self.num_classes ** 2).reshape(
            self.num_classes, self.num_classes)

    def compute(self):
        cm = self.cm.astype(np.float64)
        tp = np.diag(cm)
        fp = cm.sum(0) - tp
        fn = cm.sum(1) - tp
        denom = tp + fp + fn
        iou = np.where(denom > 0, tp / np.maximum(denom, 1.0), np.nan)   # per-class IoU
        cls_acc = np.where(cm.sum(1) > 0, tp / np.maximum(cm.sum(1), 1.0), np.nan)
        return {
            "mIoU": float(np.nanmean(iou)),
            "pixel_acc": float(tp.sum() / max(cm.sum(), 1.0)),
            "mean_acc": float(np.nanmean(cls_acc)),
            "per_class_iou": [None if np.isnan(v) else float(v) for v in iou],
        }
