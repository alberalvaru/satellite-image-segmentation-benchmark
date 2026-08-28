# src/instseg/metrics.py

from __future__ import annotations

import torch


# -----------------------------------------------------------------------------
# Loss helpers
# -----------------------------------------------------------------------------

def sum_loss_dict(
    loss_dict: dict[str, torch.Tensor],
) -> torch.Tensor:
    """
    Aggregate all loss terms returned by Mask R-CNN during training.

    Torchvision Mask R-CNN returns a dictionary containing the RPN,
    ROI head, and mask losses. Model optimization is performed using
    their sum.

    Example:
        loss_dict = model(images, targets)
        loss = sum_loss_dict(loss_dict)
    """
    if len(loss_dict) == 0:
        raise ValueError("loss_dict is empty")

    return sum(loss_dict.values())


@torch.no_grad()
def loss_dict_to_scalar_dict(
    loss_dict: dict[str, torch.Tensor],
) -> dict[str, float]:
    """
    Convert a loss dictionary to scalar values for logging.
    """
    return {
        k: float(v.detach().cpu().item())
        for k, v in loss_dict.items()
    }


# -----------------------------------------------------------------------------
# Instance-level statistics for common benchmark metrics
# -----------------------------------------------------------------------------
#
# IMPORTANT:
# These metrics are not intended to reproduce the official Ultralytics/YOLO
# evaluation metrics exactly. Instead, they provide a unified benchmark for
# comparing models under a common evaluation protocol:
#
#   - Class-aware matching
#   - Greedy one-to-one matching
#   - Mask IoU >= 0.50
#   - Prediction score >= score_thr
#
# Metric names explicitly encode the evaluation convention:
#
#   precision_mask_iou50
#   recall_mask_iou50
#   f1_mask_iou50
#   dice_mask_iou50
#
# This naming convention avoids confusion with framework-specific metrics
# such as precision, recall, F1, AP, or mAP.
# -----------------------------------------------------------------------------


def empty_instance_stats(
    num_classes: int,
    device: torch.device | None = None,
) -> dict[str, torch.Tensor]:
    """
    Create empty accumulators for instance-level metrics.

    Args:
        num_classes:
            Total number of classes, including background class 0.
        device:
            Optional device on which to initialize the accumulators.

    Returns:
        Dictionary containing per-class accumulators for true positives,
        false positives, false negatives, Dice scores, and matched instances.

    Notes:
        Background class 0 is excluded from the benchmark metrics.
    """
    kwargs = {"device": device} if device is not None else {}

    return {
        "tp": torch.zeros(num_classes, dtype=torch.float64, **kwargs),
        "fp": torch.zeros(num_classes, dtype=torch.float64, **kwargs),
        "fn": torch.zeros(num_classes, dtype=torch.float64, **kwargs),
        "dice_sum": torch.zeros(num_classes, dtype=torch.float64, **kwargs),
        "matched": torch.zeros(num_classes, dtype=torch.float64, **kwargs),
    }


@torch.no_grad()
def update_instance_stats(
    stats: dict[str, torch.Tensor],
    outputs: list[dict[str, torch.Tensor]],
    targets: list[dict[str, torch.Tensor]],
    num_classes: int,
    score_thr: float = 0.5,
    iou_thr: float = 0.5,
    mask_thr: float = 0.5,
) -> dict[str, torch.Tensor]:
    """
    Update accumulated instance-level statistics from a batch of
    predictions and ground-truth annotations.

    Args:
        stats:
            Dictionary containing the accumulated instance-level statistics.
        outputs:
            List of prediction dictionaries returned by the model in
            evaluation mode. Each dictionary is expected to contain
            ``boxes``, ``labels``, ``scores``, and ``masks``.
        targets:
            List of ground-truth dictionaries. Each dictionary is expected
            to contain ``boxes``, ``labels``, and ``masks``.
        num_classes:
            Total number of classes, including background class 0.
        score_thr:
            Minimum confidence score required to retain a prediction.
        iou_thr:
            Minimum mask IoU required for a true-positive match.
        mask_thr:
            Threshold used to binarize predicted masks.

    Returns:
        Updated dictionary of accumulated instance-level statistics.

    Notes:
        - Matching is performed independently for each class.
        - A greedy one-to-one strategy is used to maximize mask IoU.
        - Background class 0 is excluded from evaluation.
    """
    if len(outputs) != len(targets):
        raise ValueError(
            "'outputs' and 'targets' must have the same length"
        )

    for out, tgt in zip(outputs, targets):
        pred_labels = out["labels"].detach().to(torch.int64)
        pred_scores = out["scores"].detach()
        pred_masks = out["masks"].detach()  # Typically [N, 1, H, W].

        gt_labels = tgt["labels"].detach().to(torch.int64)
        gt_masks = tgt["masks"].detach()  # [M, H, W]

        pred_masks = _pred_masks_to_bool(
            pred_masks,
            mask_thr=mask_thr,
        )
        gt_masks = _gt_masks_to_bool(gt_masks)

        for cls_id in range(1, num_classes):
            pred_keep = (
                (pred_labels == cls_id)
                & (pred_scores >= score_thr)
            )
            gt_keep = gt_labels == cls_id

            pm = pred_masks[pred_keep]
            gm = gt_masks[gt_keep]

            n_pred = int(pm.shape[0])
            n_gt = int(gm.shape[0])

            if n_pred == 0 and n_gt == 0:
                continue

            if n_pred == 0:
                stats["fn"][cls_id] += n_gt
                continue

            if n_gt == 0:
                stats["fp"][cls_id] += n_pred
                continue

            iou_mat, dice_mat = pairwise_mask_iou_and_dice(pm, gm)
            matches = greedy_match_by_iou(
                iou_mat,
                iou_thr=iou_thr,
            )

            tp = len(matches)
            fp = n_pred - tp
            fn = n_gt - tp

            stats["tp"][cls_id] += tp
            stats["fp"][cls_id] += fp
            stats["fn"][cls_id] += fn

            if tp > 0:
                dice_vals = [
                    dice_mat[i, j]
                    for i, j in matches
                ]
                stats["dice_sum"][cls_id] += torch.stack(
                    dice_vals
                ).sum()
                stats["matched"][cls_id] += tp

    return stats


@torch.no_grad()
def stats_to_common_metrics_iou50(
    stats: dict[str, torch.Tensor],
    eps: float = 1e-7,
) -> dict[str, torch.Tensor]:
    """
    Convert accumulated statistics into common benchmark metrics evaluated
    at a mask IoU threshold of 0.50.

    Args:
        stats:
            Dictionary containing accumulated instance-level statistics.
        eps:
            Small numerical constant used to prevent division by zero.

    Returns:
        Dictionary containing per-class and macro-averaged metrics.

        Per-class tensors have shape ``[C]`` and include background class 0.
        Metrics for the background class are set to NaN because background
        instances are excluded from evaluation.
    """
    tp = stats["tp"].to(torch.float64)
    fp = stats["fp"].to(torch.float64)
    fn = stats["fn"].to(torch.float64)
    dice_sum = stats["dice_sum"].to(torch.float64)
    matched = stats["matched"].to(torch.float64)

    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = (2.0 * tp) / (2.0 * tp + fp + fn + eps)
    dice = dice_sum / (matched + eps)

    # Background class is excluded from metric computation.
    if len(precision) > 0:
        precision[0] = torch.nan
        recall[0] = torch.nan
        f1[0] = torch.nan
        dice[0] = torch.nan

    # Foreground classes correspond to indices 1 through C - 1.
    valid = torch.arange(
        len(tp),
        device=tp.device,
    ) >= 1

    return {
        # Per-class metrics.
        "precision_mask_iou50": precision.to(torch.float32),
        "recall_mask_iou50": recall.to(torch.float32),
        "f1_mask_iou50": f1.to(torch.float32),
        "dice_mask_iou50": dice.to(torch.float32),

        # Macro-averaged metrics across foreground classes.
        "mprecision_mask_iou50": torch.nanmean(
            precision[valid]
        ).to(torch.float32),
        "mrecall_mask_iou50": torch.nanmean(
            recall[valid]
        ).to(torch.float32),
        "mf1_mask_iou50": torch.nanmean(
            f1[valid]
        ).to(torch.float32),
        "mdice_mask_iou50": torch.nanmean(
            dice[valid]
        ).to(torch.float32),

        # Counters retained for diagnostics and logging.
        "tp": tp.to(torch.float32),
        "fp": fp.to(torch.float32),
        "fn": fn.to(torch.float32),
        "matched": matched.to(torch.float32),
    }


@torch.no_grad()
def evaluate_batch_common_metrics_iou50(
    outputs: list[dict[str, torch.Tensor]],
    targets: list[dict[str, torch.Tensor]],
    num_classes: int,
    score_thr: float = 0.5,
    mask_thr: float = 0.5,
) -> dict[str, torch.Tensor]:
    """
    Compute common benchmark metrics for a single batch at a mask IoU
    threshold of 0.50.

    This helper is equivalent to:

        stats = empty_instance_stats(...)
        stats = update_instance_stats(..., iou_thr=0.5)
        metrics = stats_to_common_metrics_iou50(stats)

    Args:
        outputs:
            List of prediction dictionaries returned by the model.
        targets:
            List of ground-truth annotation dictionaries.
        num_classes:
            Total number of classes, including background class 0.
        score_thr:
            Minimum confidence score required to retain a prediction.
        mask_thr:
            Threshold used to binarize predicted masks.

    Returns:
        Dictionary containing per-class metrics, macro-averaged metrics,
        and diagnostic counters.
    """
    device = None

    if len(outputs) > 0 and "labels" in outputs[0]:
        device = outputs[0]["labels"].device

    stats = empty_instance_stats(
        num_classes=num_classes,
        device=device,
    )
    stats = update_instance_stats(
        stats=stats,
        outputs=outputs,
        targets=targets,
        num_classes=num_classes,
        score_thr=score_thr,
        iou_thr=0.5,
        mask_thr=mask_thr,
    )

    return stats_to_common_metrics_iou50(stats)


# -----------------------------------------------------------------------------
# Pairwise mask utilities
# -----------------------------------------------------------------------------

@torch.no_grad()
def pairwise_mask_iou_and_dice(
    pred_masks: torch.Tensor,
    gt_masks: torch.Tensor,
    eps: float = 1e-7,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute pairwise IoU and Dice matrices between binary masks.

    Args:
        pred_masks:
            Binary prediction masks with shape ``[P, H, W]``.
        gt_masks:
            Binary ground-truth masks with shape ``[G, H, W]``.
        eps:
            Small numerical constant used to prevent division by zero.

    Returns:
        Tuple containing the IoU and Dice matrices, each with shape
        ``[P, G]``.
    """
    if pred_masks.ndim != 3 or gt_masks.ndim != 3:
        raise ValueError(
            "pred_masks and gt_masks must have shape [N, H, W]"
        )

    pred = pred_masks.reshape(
        pred_masks.shape[0],
        -1,
    ).to(torch.float32)
    gt = gt_masks.reshape(
        gt_masks.shape[0],
        -1,
    ).to(torch.float32)

    inter = pred @ gt.T  # [P, G]
    pred_area = pred.sum(dim=1, keepdim=True)  # [P, 1]
    gt_area = gt.sum(dim=1, keepdim=True).T  # [1, G]

    union = pred_area + gt_area - inter
    iou = inter / (union + eps)
    dice = (2.0 * inter) / (pred_area + gt_area + eps)

    return iou, dice


@torch.no_grad()
def greedy_match_by_iou(
    iou_mat: torch.Tensor,
    iou_thr: float = 0.5,
) -> list[tuple[int, int]]:
    """
    Perform greedy one-to-one matching using the highest available
    IoU values.

    Args:
        iou_mat:
            Pairwise IoU matrix with shape ``[P, G]``.
        iou_thr:
            Minimum IoU required to accept a match.

    Returns:
        List of matched prediction and ground-truth index pairs:

        ``[(pred_idx, gt_idx), ...]``
    """
    if iou_mat.numel() == 0:
        return []

    iou = iou_mat.clone()
    matches: list[tuple[int, int]] = []

    while True:
        max_val = torch.max(iou)

        if max_val < iou_thr:
            break

        flat_idx = int(torch.argmax(iou).item())
        n_gt = iou.shape[1]

        pred_idx = flat_idx // n_gt
        gt_idx = flat_idx % n_gt

        matches.append((pred_idx, gt_idx))

        # Invalidate the selected row and column to enforce
        # one-to-one matching.
        iou[pred_idx, :] = -1.0
        iou[:, gt_idx] = -1.0

    return matches


# -----------------------------------------------------------------------------
# Internal mask conversion helpers
# -----------------------------------------------------------------------------

def _pred_masks_to_bool(
    pred_masks: torch.Tensor,
    mask_thr: float = 0.5,
) -> torch.Tensor:
    """
    Convert predicted masks to boolean tensors with shape ``[N, H, W]``.

    The typical Mask R-CNN output has shape ``[N, 1, H, W]`` and contains
    values in the range ``[0, 1]``.

    Args:
        pred_masks:
            Predicted mask tensor with shape ``[N, 1, H, W]`` or
            ``[N, H, W]``.
        mask_thr:
            Threshold used to binarize mask probabilities.

    Returns:
        Boolean mask tensor with shape ``[N, H, W]``.
    """
    if pred_masks.ndim == 4 and pred_masks.shape[1] == 1:
        pred_masks = pred_masks[:, 0]
    elif pred_masks.ndim != 3:
        raise ValueError(
            f"pred_masks must have shape [N, 1, H, W] or [N, H, W], "
            f"received {tuple(pred_masks.shape)}"
        )

    return pred_masks >= mask_thr


def _gt_masks_to_bool(
    gt_masks: torch.Tensor,
) -> torch.Tensor:
    """
    Convert ground-truth masks to boolean tensors with shape ``[N, H, W]``.

    Args:
        gt_masks:
            Ground-truth mask tensor with shape ``[N, H, W]``.

    Returns:
        Boolean ground-truth mask tensor with shape ``[N, H, W]``.
    """
    if gt_masks.ndim != 3:
        raise ValueError(
            f"gt_masks must have shape [N, H, W], "
            f"received {tuple(gt_masks.shape)}"
        )

    return gt_masks.to(torch.bool)