# src/semseg/train_semseg.py

from __future__ import annotations

import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from src.utils.paths import get_data_paths
from src.semseg.metrics import (
    fast_confusion_matrix,
    cm_to_metrics,
    SoftDiceLossMultiClass,
)

# If the legacy quality-control inference pipeline is retained, it should
# be adapted to multiclass predictions using the argmax output.
# from src.semseg.inference import run_semseg_inference


def train_semseg(cfg, train_ds, val_ds, model) -> Path:
    """
    Train and validate a multiclass semantic segmentation model.

    The training pipeline includes:

    - Device selection and model initialization.
    - Training and validation DataLoader construction.
    - Cross-entropy loss with optional class weighting.
    - Optional multiclass Dice loss.
    - Automatic mixed-precision training.
    - Per-class and aggregate validation metrics.
    - TensorBoard logging.
    - Best and latest checkpoint persistence.
    - Early stopping based on the configured monitoring metric.

    Args:
        cfg:
            Semantic segmentation experiment configuration.
        train_ds:
            Training dataset.
        val_ds:
            Validation dataset.
        model:
            Semantic segmentation model.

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

    num_workers = getattr(cfg, "num_workers", 0)
    pin_memory = device.type == "cuda"

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    # -------------------
    # Optimizer
    # -------------------
    opt_name = getattr(cfg, "optimizer", "adamw").lower()
    lr = getattr(cfg, "lr", 1e-4)
    weight_decay = getattr(cfg, "weight_decay", 1e-2)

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
        opt = torch.optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=0.9,
        )

    # -------------------
    # Loss functions
    # -------------------
    num_classes = int(
        getattr(cfg, "num_classes", 3)
    )

    # An ignore index such as 255 may be used for void or unlabeled pixels.
    ignore_index = getattr(
        cfg,
        "ignore_index",
        None,
    )

    # Optional class weights used to mitigate class imbalance.
    ce_weight = getattr(
        cfg,
        "ce_weight",
        None,
    )

    if ce_weight is not None:
        ce_weight = torch.tensor(
            ce_weight,
            dtype=torch.float32,
            device=device,
        )

    ce = torch.nn.CrossEntropyLoss(
        weight=ce_weight,
        ignore_index=(
            ignore_index
            if ignore_index is not None
            else -100
        ),
    )

    dice_weight = float(
        getattr(cfg, "dice_weight", 0.0)
    )
    dice_loss = SoftDiceLossMultiClass(
        num_classes=num_classes,
        ignore_index=ignore_index,
    )

    # -------------------
    # Experiment directories
    # -------------------
    runs_root = Path(
        getattr(cfg, "runs_dir", "runs")
    )
    run_dir = runs_root / "semseg" / cfg.run_name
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
    # Checkpoint monitoring metric
    # -------------------
    # By default, the best checkpoint is selected using mean IoU
    # computed without the background class.
    monitor = getattr(
        cfg,
        "monitor",
        "miou_nobg",
    )
    best_score = -1.0
    epochs_no_improve = 0
    best_epoch = 0

    class_names = getattr(
        cfg,
        "class_names",
        None,
    )

    # Use generic class identifiers when explicit names are unavailable.
    if not class_names:
        class_names = {
            i: f"class_{i}"
            for i in range(num_classes)
        }

    # Define the classes included in aggregate metrics.
    # The background class is excluded by default.
    exclude_bg = bool(
        getattr(
            cfg,
            "exclude_background_from_metrics",
            True,
        )
    )
    metric_classes = list(range(num_classes))

    if exclude_bg and 0 in metric_classes:
        metric_classes = [
            c
            for c in metric_classes
            if c != 0
        ]

    # -------------------
    # Elapsed-time logging
    # -------------------
    # Record elapsed time from the start of the experiment for TensorBoard.
    run_start_time = time.perf_counter()

    for epoch in range(1, cfg.epochs + 1):
        epoch_start_time = time.perf_counter()

        # ===================
        # Training phase
        # ===================
        model.train()
        train_loss_sum = 0.0

        for img, mask in train_loader:
            img = img.to(
                device,
                non_blocking=True,
            )
            mask = mask.to(
                device,
                non_blocking=True,
            ).long()  # [B, H, W]

            opt.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled,
            ):
                logits = model(img)  # [B, C, H, W]
                loss = ce(logits, mask)

                if dice_weight > 0:
                    loss = (
                        (1 - dice_weight) * loss
                        + dice_weight * dice_loss(logits, mask)
                    )

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            train_loss_sum += float(loss.item())

        train_loss = (
            train_loss_sum
            / max(1, len(train_loader))
        )
        writer.add_scalar(
            "loss/train",
            train_loss,
            epoch,
        )

        # ===================
        # Validation phase
        # ===================
        model.eval()
        val_loss_sum = 0.0
        cm = torch.zeros(
            (num_classes, num_classes),
            dtype=torch.int64,
            device="cpu",
        )

        with torch.no_grad():
            for img, mask in val_loader:
                img = img.to(
                    device,
                    non_blocking=True,
                )
                mask = mask.to(
                    device,
                    non_blocking=True,
                ).long()

                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=amp_enabled,
                ):
                    logits = model(img)
                    loss_v = ce(logits, mask)

                    if dice_weight > 0:
                        loss_v = (
                            (1 - dice_weight) * loss_v
                            + dice_weight * dice_loss(logits, mask)
                        )

                val_loss_sum += float(loss_v.item())

                pred = torch.argmax(
                    logits,
                    dim=1,
                )  # [B, H, W]

                cm_batch = fast_confusion_matrix(
                    pred=pred.detach().to("cpu"),
                    target=mask.detach().to("cpu"),
                    num_classes=num_classes,
                    ignore_index=ignore_index,
                )
                cm += cm_batch

        val_loss = (
            val_loss_sum
            / max(1, len(val_loader))
        )
        writer.add_scalar(
            "loss/val",
            val_loss,
            epoch,
        )

        m = cm_to_metrics(cm)

        # Compute aggregate metrics.
        iou = m["iou"]
        dice = m["dice"]
        prec = m["precision"]
        rec = m["recall"]

        miou = float(
            iou.mean().item()
        )
        mdice = float(
            dice.mean().item()
        )

        miou_nobg = (
            float(iou[metric_classes].mean().item())
            if metric_classes
            else miou
        )
        mdice_nobg = (
            float(dice[metric_classes].mean().item())
            if metric_classes
            else mdice
        )

        writer.add_scalar(
            "metrics/mIoU",
            miou,
            epoch,
        )
        writer.add_scalar(
            "metrics/mDice",
            mdice,
            epoch,
        )
        writer.add_scalar(
            "metrics/mIoU_noBG",
            miou_nobg,
            epoch,
        )
        writer.add_scalar(
            "metrics/mDice_noBG",
            mdice_nobg,
            epoch,
        )

        # Record per-class validation metrics.
        for c in range(num_classes):
            name = class_names.get(
                c,
                str(c),
            )

            writer.add_scalar(
                f"metrics/IoU/{name}",
                float(iou[c].item()),
                epoch,
            )
            writer.add_scalar(
                f"metrics/Dice/{name}",
                float(dice[c].item()),
                epoch,
            )
            writer.add_scalar(
                f"metrics/Precision/{name}",
                float(prec[c].item()),
                epoch,
            )
            writer.add_scalar(
                f"metrics/Recall/{name}",
                float(rec[c].item()),
                epoch,
            )

        # ===================
        # TensorBoard timing metrics
        # ===================
        relative_sec = (
            time.perf_counter()
            - run_start_time
        )
        epoch_sec = (
            time.perf_counter()
            - epoch_start_time
        )

        writer.add_scalar(
            "time/relative_sec",
            relative_sec,
            epoch,
        )
        writer.add_scalar(
            "time/relative_min",
            relative_sec / 60.0,
            epoch,
        )
        writer.add_scalar(
            "time/epoch_sec",
            epoch_sec,
            epoch,
        )

        # ===================
        # Checkpoint management
        # ===================
        last_path = weights_dir / "last.pt"

        torch.save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "cfg": getattr(
                    cfg,
                    "__dict__",
                    None,
                ),
            },
            last_path,
        )

        # Select the score associated with the configured monitoring metric.
        if monitor == "miou":
            score = miou
        elif monitor == "mdice":
            score = mdice
        elif monitor == "mdice_nobg":
            score = mdice_nobg
        else:
            score = miou_nobg  # Default monitoring metric.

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
                    "cfg": getattr(
                        cfg,
                        "__dict__",
                        None,
                    ),
                },
                best_path,
            )
        else:
            epochs_no_improve += 1

        dt = (
            time.perf_counter()
            - epoch_start_time
        )

        print(
            f"[{epoch:03d}/{cfg.epochs}] "
            f"train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} "
            f"mIoU(noBG)={miou_nobg:.4f} "
            f"mDice(noBG)={mdice_nobg:.4f} "
            f"(dt={dt:.1f}s) "
            f"no_improve={epochs_no_improve}/{cfg.patience}"
        )

        if epochs_no_improve >= cfg.patience:
            print(
                f"[EARLY STOP] No improvement was observed for "
                f"{cfg.patience} epochs. "
                f"Best epoch={best_epoch} "
                f"best_score={best_score:.4f}"
            )
            break

    writer.close()

    print(
        f"[DONE] Best {monitor}: {best_score:.4f} "
        f"at epoch {best_epoch} -> {run_dir}"
    )

    return run_dir