# src/instseg/trainer.py

from __future__ import annotations

import time
from pathlib import Path
import json

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from src.instseg.collate import instseg_collate_fn
from src.instseg.metrics import (
    sum_loss_dict,
    loss_dict_to_scalar_dict,
    empty_instance_stats,
    update_instance_stats,
    stats_to_common_metrics_iou50,
)
from src.utils.coco_export import export_to_coco
from src.utils.coco_eval import run_coco_eval_bbox, run_coco_eval_segm
from src.instseg.coco_results import (
    build_val_samples_from_dataset_df,
    outputs_to_coco_results,
    save_coco_results,
)


# -----------------------------------------------------------------------------
# Internal helpers
# -----------------------------------------------------------------------------

def _move_targets_to_device(targets, device: torch.device):
    moved = []

    for t in targets:
        td = {}

        for k, v in t.items():
            if torch.is_tensor(v):
                td[k] = v.to(device, non_blocking=True)
            else:
                td[k] = v

        moved.append(td)

    return moved


def _cfg_to_dict(cfg):
    # Configurations that use slots may not expose a __dict__ attribute.
    # Returning None is acceptable for checkpoint serialization.
    return getattr(cfg, "__dict__", None)


def _normalize_class_names(
    cfg,
    num_classes: int,
) -> dict[int, str]:
    class_names = getattr(cfg, "class_names", None)

    default_names = {
        0: "background",
        1: "building",
        2: "road",
    }

    if class_names is None:
        if num_classes == 3:
            return default_names

        return {
            i: f"class_{i}"
            for i in range(num_classes)
        }

    if isinstance(class_names, dict):
        return {
            int(k): str(v)
            for k, v in class_names.items()
        }

    if isinstance(class_names, (list, tuple)):
        return {
            i: str(v)
            for i, v in enumerate(class_names)
        }

    return {
        i: f"class_{i}"
        for i in range(num_classes)
    }


def _average_scalar_dict(
    accum: dict[str, float],
    denom: int,
) -> dict[str, float]:
    denom = max(1, int(denom))

    return {
        k: float(v) / denom
        for k, v in accum.items()
    }


@torch.no_grad()
def _compute_detection_loss_in_eval(
    model,
    images,
    targets,
    device: torch.device,
    amp_enabled: bool,
):
    """
    Compute the validation loss dictionary by temporarily enabling
    training mode.

    Torchvision detection and instance segmentation models return loss
    dictionaries only in training mode. In evaluation mode, they return
    predictions instead.

    This function provides a practical approximation of validation loss by:

    - Preserving the current model mode.
    - Temporarily enabling training mode.
    - Computing the loss dictionary with gradient tracking disabled.
    - Restoring the previous model mode.
    """
    was_training = model.training
    model.train()

    try:
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=amp_enabled,
        ):
            loss_dict = model(images, targets)
    finally:
        model.train(was_training)

    return loss_dict


@torch.no_grad()
def _finalize_best_full_eval(
    cfg,
    model,
    val_loader,
    val_samples,
    coco_gt_json: Path,
    run_dir: Path,
    weights_dir: Path,
    device: torch.device,
    amp_enabled: bool,
    total_train_sec: float,
) -> dict | None:
    """
    Evaluate the best checkpoint after training using the complete
    COCO evaluation protocol.

    The evaluation includes:

    - Bounding-box mAP50-95, mAP50, and mAP75.
    - Segmentation mAP50-95, mAP50, and mAP75.
    - Per-class segmentation metrics.

    The following artifacts are generated:

    - ``best_checkpoint_full_eval.json``
    - ``best_checkpoint_full_eval.txt``
    - ``best_pred.coco.json``

    Returns:
        Dictionary containing the final evaluation summary, or ``None``
        if the best checkpoint is unavailable.
    """
    best_path = weights_dir / "best.pt"

    if not best_path.exists():
        print(
            "[WARN] best.pt was not found. "
            "The final full evaluation was skipped."
        )
        return None

    # ------------------------------------------------------------------
    # 1) Load the best checkpoint.
    # ------------------------------------------------------------------
    ckpt = torch.load(best_path, map_location="cpu")
    model.load_state_dict(ckpt["model"], strict=True)
    model.to(device).eval()

    mask_thr = float(
        getattr(cfg, "metric_mask_thr", 0.5)
    )
    coco_score_thr = float(
        getattr(cfg, "coco_score_thr", 0.001)
    )

    # ------------------------------------------------------------------
    # 2) Run full validation inference using the best checkpoint.
    # ------------------------------------------------------------------
    coco_pred_results: list[dict] = []
    sample_ptr = 0

    with torch.no_grad():
        for images, _targets in val_loader:
            images = [
                img.to(device, non_blocking=True)
                for img in images
            ]

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled,
            ):
                outputs = model(images)

            batch_samples = val_samples[
                sample_ptr: sample_ptr + len(outputs)
            ]
            sample_ptr += len(outputs)

            coco_pred_results.extend(
                outputs_to_coco_results(
                    outputs=outputs,
                    batch_samples=batch_samples,
                    score_thr=coco_score_thr,
                    mask_thr=mask_thr,
                    label_to_category_id={1: 1, 2: 2},
                )
            )

    best_pred_json = run_dir / "best_pred.coco.json"
    save_coco_results(
        coco_pred_results,
        best_pred_json,
    )

    # ------------------------------------------------------------------
    # 3) Run the final COCO evaluation for the best checkpoint.
    # ------------------------------------------------------------------
    bbox_stats = run_coco_eval_bbox(
        coco_gt_json,
        best_pred_json,
        verbose=True,
    )
    segm_stats, segm_per_class = run_coco_eval_segm(
        coco_gt_json,
        best_pred_json,
        return_per_class=True,
        verbose=True,
    )

    summary = {
        "ckpt_name": "best.pt",
        "best_epoch": int(
            ckpt.get(
                "best_epoch",
                ckpt.get("epoch", -1),
            )
        ),
        "best_score": float(
            ckpt.get("best_score", -1.0)
        ),
        "monitor": str(
            ckpt.get(
                "monitor",
                getattr(cfg, "monitor", "bbox_map_5095"),
            )
        ),

        "train_total_sec": float(total_train_sec),
        "train_total_min": float(total_train_sec / 60.0),

        "bbox_map_5095": float(bbox_stats[0]),
        "bbox_map50": float(bbox_stats[1]),
        "bbox_map75": float(bbox_stats[2]),

        "segm_map_5095": float(segm_stats[0]),
        "segm_map50": float(segm_stats[1]),
        "segm_map75": float(segm_stats[2]),

        "segm_per_class": segm_per_class,
    }

    # ------------------------------------------------------------------
    # 4) Persist the final evaluation summary.
    # ------------------------------------------------------------------
    out_json = run_dir / "best_checkpoint_full_eval.json"
    out_txt = run_dir / "best_checkpoint_full_eval.txt"

    out_json.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    txt_lines = [
        "=" * 80,
        "BEST CHECKPOINT - COMPLETE FINAL EVALUATION",
        "=" * 80,
        f"checkpoint:     {summary['ckpt_name']}",
        f"best_epoch:     {summary['best_epoch']}",
        f"best_score:     {summary['best_score']:.6f}",
        f"monitor:        {summary['monitor']}",
        "",
        f"train_total_s:  {summary['train_total_sec']:.3f}",
        f"train_total_m:  {summary['train_total_min']:.3f}",
        "",
        f"bbox mAP50-95:  {summary['bbox_map_5095']:.6f}",
        f"bbox mAP50:     {summary['bbox_map50']:.6f}",
        f"bbox mAP75:     {summary['bbox_map75']:.6f}",
        "",
        f"segm mAP50-95:  {summary['segm_map_5095']:.6f}",
        f"segm mAP50:     {summary['segm_map50']:.6f}",
        f"segm mAP75:     {summary['segm_map75']:.6f}",
        "",
        "Segmentation metrics by class:",
    ]

    for cls_name, vals in summary["segm_per_class"].items():
        txt_lines.append(
            f"  - {cls_name}: "
            f"AP50-95={float(vals['ap_5095']):.6f} | "
            f"AP50={float(vals['ap50']):.6f}"
        )

    txt_lines.append("=" * 80)

    out_txt.write_text(
        "\n".join(txt_lines),
        encoding="utf-8",
    )

    print(
        "[OK] Final full evaluation of the best checkpoint "
        f"saved to: {out_json}"
    )

    return summary


# -----------------------------------------------------------------------------
# Main trainer
# -----------------------------------------------------------------------------

def train_instseg(
    cfg,
    train_ds,
    val_ds,
    model,
) -> Path:
    """
    Train and evaluate a Mask R-CNN instance segmentation model using
    the torchvision detection API.

    Responsibilities:

    - Move the model to the configured device.
    - Build the training and validation DataLoaders.
    - Configure the optimizer.
    - Train the model for the configured number of epochs.
    - Validate the model using:
        - Internal benchmark metrics at mask IoU 0.50.
        - COCO bounding-box and segmentation metrics.
    - Select the best checkpoint according to COCO bounding-box
      mAP50-95 by default.
    - Save the latest and best checkpoints.
    - Record losses and evaluation metrics in TensorBoard.

    Returns:
        Path to the experiment run directory.
    """
    device = torch.device(
        cfg.device
        if hasattr(cfg, "device")
        else (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )
    )
    model = model.to(device)

    num_workers = int(
        getattr(cfg, "num_workers", 0)
    )
    pin_memory = bool(
        getattr(
            cfg,
            "pin_memory",
            device.type == "cuda",
        )
    )
    drop_last = bool(
        getattr(cfg, "drop_last", False)
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        collate_fn=instseg_collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        collate_fn=instseg_collate_fn,
    )

    # -------------------
    # Optimizer
    # -------------------
    opt_name = getattr(
        cfg,
        "optimizer",
        "adamw",
    ).lower()
    lr = float(
        getattr(cfg, "lr", 1e-4)
    )
    weight_decay = float(
        getattr(cfg, "weight_decay", 1e-4)
    )

    if opt_name == "adamw":
        opt = torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
        )
    elif opt_name == "adam":
        opt = torch.optim.Adam(
            model.parameters(),
            lr=lr,
        )
    else:
        momentum = float(
            getattr(cfg, "momentum", 0.9)
        )
        opt = torch.optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
        )

    # -------------------
    # Run directories
    # -------------------
    runs_root = Path(
        getattr(cfg, "runs_dir", "runs")
    )
    run_dir = runs_root / "instseg" / cfg.run_name
    weights_dir = run_dir / "weights"
    tb_dir = run_dir / "tb"

    weights_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    tb_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    writer = SummaryWriter(
        log_dir=str(tb_dir)
    )

    # -------------------
    # Automatic mixed precision
    # -------------------
    amp_enabled = bool(
        getattr(cfg, "amp", True)
        and device.type == "cuda"
    )
    scaler = torch.amp.GradScaler(
        enabled=amp_enabled
    )

    # -------------------
    # Class names and evaluation thresholds
    # -------------------
    num_classes = int(
        getattr(cfg, "num_classes", 3)
    )
    class_names = _normalize_class_names(
        cfg,
        num_classes=num_classes,
    )

    # Thresholds used by the internal benchmark metrics at mask IoU 0.50.
    score_thr = float(
        getattr(cfg, "metric_score_thr", 0.5)
    )
    mask_thr = float(
        getattr(cfg, "metric_mask_thr", 0.5)
    )

    # Use a low confidence threshold for COCO evaluation.
    # AP and mAP depend on prediction score ranking, so predictions
    # should not be filtered aggressively before evaluation.
    coco_score_thr = float(
        getattr(cfg, "coco_score_thr", 0.001)
    )

    # -------------------
    # Checkpoint monitor
    # -------------------
    # Follow the common benchmark convention used for the YOLO models.
    monitor = getattr(
        cfg,
        "monitor",
        "bbox_map_5095",
    )
    valid_monitors = {
        "bbox_map_5095",
        "bbox_map50",
        "segm_map_5095",
        "segm_map50",
    }

    if monitor not in valid_monitors:
        raise ValueError(
            f"Invalid monitor: {monitor}. "
            f"Expected one of {sorted(valid_monitors)}"
        )

    best_score = -1.0
    best_epoch = 0
    epochs_no_improve = 0
    patience = int(
        getattr(cfg, "patience", 10)
    )

    # -------------------
    # Export validation ground truth to COCO format once.
    # -------------------
    val_samples = build_val_samples_from_dataset_df(
        val_ds
    )
    coco_gt_json = run_dir / "val_gt.coco.json"

    export_to_coco(
        cfg=cfg,
        samples=val_samples,
        out_path=coco_gt_json,
        split_name="val_gt",
    )

    # -------------------
    # Training loop
    # -------------------
    total_train_t0 = time.time()

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()

        # ===================
        # Training phase
        # ===================
        model.train()
        train_loss_sum = 0.0
        train_loss_items_sum: dict[str, float] = {}

        for images, targets in train_loader:
            images = [
                img.to(device, non_blocking=True)
                for img in images
            ]
            targets = _move_targets_to_device(
                targets,
                device,
            )

            opt.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled,
            ):
                loss_dict = model(images, targets)
                loss = sum_loss_dict(loss_dict)

            scaler.scale(loss).backward()

            grad_clip = float(
                getattr(cfg, "grad_clip_norm", 0.0)
            )

            if grad_clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    grad_clip,
                )

            scaler.step(opt)
            scaler.update()

            train_loss_sum += float(loss.item())
            loss_items = loss_dict_to_scalar_dict(
                loss_dict
            )

            for k, v in loss_items.items():
                train_loss_items_sum[k] = (
                    train_loss_items_sum.get(k, 0.0) + v
                )

        train_loss = (
            train_loss_sum
            / max(1, len(train_loader))
        )
        train_loss_items = _average_scalar_dict(
            train_loss_items_sum,
            len(train_loader),
        )

        writer.add_scalar(
            "loss/train_total",
            train_loss,
            epoch,
        )

        for k, v in train_loss_items.items():
            writer.add_scalar(
                f"loss_train_items/{k}",
                v,
                epoch,
            )

        # ===================
        # Validation phase
        # ===================
        model.eval()
        val_loss_sum = 0.0
        val_loss_items_sum: dict[str, float] = {}
        stats = empty_instance_stats(
            num_classes=num_classes,
            device=device,
        )

        # Accumulate COCO-formatted predictions for the complete epoch.
        coco_pred_results: list[dict] = []
        sample_ptr = 0

        with torch.no_grad():
            for images, targets in val_loader:
                images = [
                    img.to(device, non_blocking=True)
                    for img in images
                ]
                targets = _move_targets_to_device(
                    targets,
                    device,
                )

                # ----------------------------------------------------------
                # 1) Generate predictions for the internal and COCO metrics.
                # ----------------------------------------------------------
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=amp_enabled,
                ):
                    outputs = model(images)

                # Update internal benchmark metrics at mask IoU 0.50.
                stats = update_instance_stats(
                    stats=stats,
                    outputs=outputs,
                    targets=targets,
                    num_classes=num_classes,
                    score_thr=score_thr,
                    iou_thr=0.5,
                    mask_thr=mask_thr,
                )

                # Convert the current batch to COCO results format.
                batch_samples = val_samples[
                    sample_ptr: sample_ptr + len(outputs)
                ]
                sample_ptr += len(outputs)

                coco_pred_results.extend(
                    outputs_to_coco_results(
                        outputs=outputs,
                        batch_samples=batch_samples,
                        score_thr=coco_score_thr,
                        mask_thr=mask_thr,
                        label_to_category_id={1: 1, 2: 2},
                    )
                )

                # ----------------------------------------------------------
                # 2) Approximate the validation loss using a temporary
                #    training-mode forward pass.
                # ----------------------------------------------------------
                loss_dict_v = _compute_detection_loss_in_eval(
                    model=model,
                    images=images,
                    targets=targets,
                    device=device,
                    amp_enabled=amp_enabled,
                )
                loss_v = sum_loss_dict(loss_dict_v)

                val_loss_sum += float(loss_v.item())
                loss_items_v = loss_dict_to_scalar_dict(
                    loss_dict_v
                )

                for k, v in loss_items_v.items():
                    val_loss_items_sum[k] = (
                        val_loss_items_sum.get(k, 0.0) + v
                    )

        val_loss = (
            val_loss_sum
            / max(1, len(val_loader))
        )
        val_loss_items = _average_scalar_dict(
            val_loss_items_sum,
            len(val_loader),
        )

        writer.add_scalar(
            "loss/val_total",
            val_loss,
            epoch,
        )

        for k, v in val_loss_items.items():
            writer.add_scalar(
                f"loss_val_items/{k}",
                v,
                epoch,
            )

        # -------------------
        # Internal benchmark metrics at mask IoU 0.50
        # -------------------
        m = stats_to_common_metrics_iou50(stats)

        mprecision = float(
            m["mprecision_mask_iou50"].item()
        )
        mrecall = float(
            m["mrecall_mask_iou50"].item()
        )
        mf1 = float(
            m["mf1_mask_iou50"].item()
        )
        mdice = float(
            m["mdice_mask_iou50"].item()
        )

        writer.add_scalar(
            "metrics/mprecision_mask_iou50",
            mprecision,
            epoch,
        )
        writer.add_scalar(
            "metrics/mrecall_mask_iou50",
            mrecall,
            epoch,
        )
        writer.add_scalar(
            "metrics/mf1_mask_iou50",
            mf1,
            epoch,
        )
        writer.add_scalar(
            "metrics/mdice_mask_iou50",
            mdice,
            epoch,
        )

        precision_pc = m["precision_mask_iou50"]
        recall_pc = m["recall_mask_iou50"]
        f1_pc = m["f1_mask_iou50"]
        dice_pc = m["dice_mask_iou50"]
        tp_pc = m["tp"]
        fp_pc = m["fp"]
        fn_pc = m["fn"]

        for c in range(1, num_classes):
            name = class_names.get(c, str(c))

            writer.add_scalar(
                f"metrics/precision_mask_iou50/{name}",
                float(precision_pc[c].item()),
                epoch,
            )
            writer.add_scalar(
                f"metrics/recall_mask_iou50/{name}",
                float(recall_pc[c].item()),
                epoch,
            )
            writer.add_scalar(
                f"metrics/f1_mask_iou50/{name}",
                float(f1_pc[c].item()),
                epoch,
            )
            writer.add_scalar(
                f"metrics/dice_mask_iou50/{name}",
                float(dice_pc[c].item()),
                epoch,
            )
            writer.add_scalar(
                f"metrics_counts/tp/{name}",
                float(tp_pc[c].item()),
                epoch,
            )
            writer.add_scalar(
                f"metrics_counts/fp/{name}",
                float(fp_pc[c].item()),
                epoch,
            )
            writer.add_scalar(
                f"metrics_counts/fn/{name}",
                float(fn_pc[c].item()),
                epoch,
            )

        # -------------------
        # COCO evaluation for the current epoch
        # -------------------
        coco_pred_json = (
            run_dir / "val_pred_last_epoch.coco.json"
        )
        save_coco_results(
            coco_pred_results,
            coco_pred_json,
        )

        bbox_stats = run_coco_eval_bbox(
            coco_gt_json,
            coco_pred_json,
            verbose=False,
        )
        segm_stats = run_coco_eval_segm(
            coco_gt_json,
            coco_pred_json,
            return_per_class=False,
            verbose=False,
        )

        bbox_map_5095 = float(bbox_stats[0])
        bbox_map50 = float(bbox_stats[1])
        segm_map_5095 = float(segm_stats[0])
        segm_map50 = float(segm_stats[1])

        writer.add_scalar(
            "metrics/bbox_map_5095",
            bbox_map_5095,
            epoch,
        )
        writer.add_scalar(
            "metrics/bbox_map50",
            bbox_map50,
            epoch,
        )
        writer.add_scalar(
            "metrics/segm_map_5095",
            segm_map_5095,
            epoch,
        )
        writer.add_scalar(
            "metrics/segm_map50",
            segm_map50,
            epoch,
        )

        # -------------------
        # Checkpoint management
        # -------------------
        last_path = weights_dir / "last.pt"

        torch.save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "cfg": _cfg_to_dict(cfg),
            },
            last_path,
        )

        score = {
            "bbox_map_5095": bbox_map_5095,
            "bbox_map50": bbox_map50,
            "segm_map_5095": segm_map_5095,
            "segm_map50": segm_map50,
        }[monitor]

        if score > best_score:
            best_score = score
            best_epoch = epoch
            epochs_no_improve = 0

            best_path = weights_dir / "best.pt"

            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "opt": opt.state_dict(),
                    "best_score": best_score,
                    "best_epoch": best_epoch,
                    "monitor": monitor,
                    "cfg": _cfg_to_dict(cfg),
                },
                best_path,
            )
        else:
            epochs_no_improve += 1

        dt = time.time() - t0

        print(
            f"[{epoch:03d}/{cfg.epochs}] "
            f"train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} "
            f"bbox_mAP50-95={bbox_map_5095:.4f} "
            f"bbox_mAP50={bbox_map50:.4f} "
            f"segm_mAP50-95={segm_map_5095:.4f} "
            f"segm_mAP50={segm_map50:.4f} "
            f"(dt={dt:.1f}s) "
            f"no_improve={epochs_no_improve}/{patience}"
        )

        if epochs_no_improve >= patience:
            print(
                f"[EARLY STOP] No improvement was observed for "
                f"{patience} epochs. "
                f"Best epoch={best_epoch} "
                f"best_score={best_score:.4f}"
            )
            break

    writer.close()

    total_train_sec = time.time() - total_train_t0

    best_full = _finalize_best_full_eval(
        cfg=cfg,
        model=model,
        val_loader=val_loader,
        val_samples=val_samples,
        coco_gt_json=coco_gt_json,
        run_dir=run_dir,
        weights_dir=weights_dir,
        device=device,
        amp_enabled=amp_enabled,
        total_train_sec=total_train_sec,
    )

    print(
        f"[DONE] Best {monitor}: {best_score:.4f} "
        f"at epoch {best_epoch} -> {run_dir}"
    )

    if best_full is not None:
        print(
            "[DONE] Final evaluation of the best checkpoint | "
            f"bbox mAP50-95={best_full['bbox_map_5095']:.4f} | "
            f"segm mAP50-95={best_full['segm_map_5095']:.4f} | "
            f"train_total_min={best_full['train_total_min']:.2f}"
        )

    return run_dir