# src/semseg/metrics.py
from __future__ import annotations

import torch


@torch.no_grad()
def fast_confusion_matrix(
    pred: torch.Tensor,
    target: torch.Tensor,
    num_classes: int,
    ignore_index: int | None = None,
) -> torch.Tensor:
    """
    pred:   Long [B,H,W] (0..C-1)
    target: Long [B,H,W] (0..C-1)
    returns: cm [C,C] where cm[t,p] counts pixels with target=t and pred=p
    """
    if pred.ndim == 2:
        pred = pred.unsqueeze(0)
    if target.ndim == 2:
        target = target.unsqueeze(0)

    pred = pred.reshape(-1).to(torch.int64)
    target = target.reshape(-1).to(torch.int64)

    if ignore_index is not None:
        mask = target != ignore_index
        pred = pred[mask]
        target = target[mask]

    k = (target >= 0) & (target < num_classes)
    pred = pred[k]
    target = target[k]

    idx = target * num_classes + pred
    cm = torch.bincount(idx, minlength=num_classes * num_classes).reshape(num_classes, num_classes)
    return cm


def cm_to_metrics(cm: torch.Tensor, eps: float = 1e-7) -> dict[str, torch.Tensor]:
    """
    cm: [C,C] where rows=gt, columns=pred
    returns tensors per class: iou, dice, precision, recall + aggregated miou, mdice
    """
    cm = cm.to(torch.float32)
    tp = torch.diag(cm)
    fp = cm.sum(dim=0) - tp
    fn = cm.sum(dim=1) - tp

    iou = tp / (tp + fp + fn + eps)
    dice = (2 * tp) / (2 * tp + fp + fn + eps)
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)

    return {
        "iou": iou,
        "dice": dice,
        "precision": precision,
        "recall": recall,
        "miou": iou.mean(),
        "mdice": dice.mean(),
    }


class SoftDiceLossMultiClass(torch.nn.Module):
    """
    Dice loss multiclass from logits [B,C,H,W] and target [B,H,W].
    (Uses softmax + one-hot). Generic for C>=2.
    """
    def __init__(self, num_classes: int, ignore_index: int | None = None, eps: float = 1e-7):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.eps = eps

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # logits: [B,C,H,W], target: [B,H,W]
        probs = torch.softmax(logits, dim=1)

        if self.ignore_index is not None:
            mask = (target != self.ignore_index).unsqueeze(1)  # [B,1,H,W]
        else:
            mask = None

        # one-hot target
        tgt = torch.nn.functional.one_hot(target.clamp(min=0), num_classes=self.num_classes)  # [B,H,W,C]
        tgt = tgt.permute(0, 3, 1, 2).to(probs.dtype)  # [B,C,H,W]

        if mask is not None:
            probs = probs * mask
            tgt = tgt * mask

        # Dice per class (average)
        dims = (0, 2, 3)
        inter = (probs * tgt).sum(dims)
        denom = (probs + tgt).sum(dims)
        dice = (2 * inter + self.eps) / (denom + self.eps)
        return 1.0 - dice.mean()