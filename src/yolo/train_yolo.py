# src/yolo/train_yolo.py

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault(
    "OPENCV_LOG_LEVEL",
    "ERROR",
)  # Reduce OpenCV logging noise, including TIFF-related warnings.

import re
import sys
from pathlib import Path
from contextlib import contextmanager

import pandas as pd
from torch.utils.tensorboard import SummaryWriter
from ultralytics import YOLO

from src.utils.paths import get_data_paths
from src.config.yolo import YoloExperimentConfig


# -----------------------------------------------------------------------------
# stderr filtering utilities
# -----------------------------------------------------------------------------

class _FilteredStream:
    """
    Stream wrapper that suppresses messages matching a set of regular
    expression patterns.
    """

    def __init__(self, stream, patterns):
        self.stream = stream
        self.patterns = [
            re.compile(p, re.IGNORECASE)
            for p in patterns
        ]

    def write(self, msg):
        if any(
            p.search(msg)
            for p in self.patterns
        ):
            return

        self.stream.write(msg)

    def flush(self):
        self.stream.flush()


@contextmanager
def filter_stderr(patterns):
    """
    Temporarily filter selected messages written to stderr.

    Args:
        patterns:
            List of regular-expression patterns that should be
            suppressed while the context is active.
    """
    old_stderr = sys.stderr
    sys.stderr = _FilteredStream(
        sys.stderr,
        patterns,
    )

    try:
        yield

    finally:
        sys.stderr = old_stderr


def yolo_csv_to_tensorboard(
    csv_path: Path,
    tb_dir: Path,
    prefix: str = "yolo",
) -> None:
    """
    Export all numeric metrics from a YOLO results.csv file to
    TensorBoard.

    Args:
        csv_path:
            Path to the YOLO training results CSV file.
        tb_dir:
            TensorBoard log directory.
        prefix:
            Metric namespace prefix.
    """
    df = pd.read_csv(csv_path)

    tb_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    writer = SummaryWriter(
        log_dir=str(tb_dir)
    )

    steps = (
        df["epoch"].astype(int).tolist()
        if "epoch" in df.columns
        else list(range(len(df)))
    )

    for col in df.columns:
        if col == "epoch":
            continue

        if pd.api.types.is_numeric_dtype(df[col]):
            for step, val in zip(
                steps,
                df[col].tolist(),
            ):
                if pd.notna(val):
                    writer.add_scalar(
                        f"{prefix}/{col}",
                        float(val),
                        step,
                    )

    writer.flush()
    writer.close()

    print(
        f"[OK] TensorBoard logs written to: {tb_dir}"
    )


def train_yolo(
    cfg: YoloExperimentConfig,
) -> Path:
    """
    Train a YOLO instance segmentation model using the Ultralytics
    training pipeline.

    The procedure:

    - Loads the derived dataset.
    - Builds the training configuration.
    - Runs training with optional custom augmentation settings.
    - Exports YOLO metrics to TensorBoard.
    - Optionally performs an additional validation diagnostic.

    Args:
        cfg:
            YOLO experiment configuration.

    Returns:
        Path to the Ultralytics run directory.
    """
    print("=" * 80)
    print("YOLO TRAINING STARTED")
    print("=" * 80)

    paths = get_data_paths(
        getattr(cfg, "data_root", "data")
    )

    dataset_dir = (
        paths.derived
        / "yolo"
        / cfg.yolo_build_name
    )

    data_yaml = dataset_dir / "data.yaml"

    if not data_yaml.exists():
        raise FileNotFoundError(
            f"data.yaml was not found at: {data_yaml}. "
            "Run the YOLO dataset builder first."
        )

    model = YOLO(cfg.model_name)

    # Experiment summary for reproducibility and debugging.
    print("[INFO] Run:", cfg.run_name)
    print("[INFO] AOIs:", cfg.use_aois)
    print(
        "[INFO] epochs/imgsz/batch:",
        cfg.epochs,
        cfg.img_size,
        cfg.batch_size,
    )
    print("[INFO] Dataset:", dataset_dir)
    print(
        "[INFO] include_classes:",
        cfg.include_classes,
    )
    print(
        "[INFO] image_copy_format:",
        getattr(
            cfg,
            "image_copy_format",
            "tif",
        ),
    )
    print(
        "[INFO] use_ultralytics_default_aug:",
        getattr(
            cfg,
            "use_ultralytics_default_aug",
            False,
        ),
    )

    train_kwargs = dict(
        data=str(data_yaml),
        epochs=cfg.epochs,
        imgsz=cfg.img_size,
        batch=cfg.batch_size,
        workers=cfg.workers,
        device=cfg.device,
        name=cfg.run_name,
        seed=cfg.seed,
        val=True,
        plots=True,
        verbose=True,
        save_period=cfg.save_period,
    )

    # Explicitly pass augmentation parameters unless the framework
    # defaults are intentionally enabled.
    if not getattr(
        cfg,
        "use_ultralytics_default_aug",
        False,
    ):
        train_kwargs.update(
            dict(
                hsv_h=cfg.hsv_h,
                hsv_s=cfg.hsv_s,
                hsv_v=cfg.hsv_v,
                translate=cfg.translate,
                scale=cfg.scale,
                shear=cfg.shear,
                perspective=cfg.perspective,
                fliplr=cfg.fliplr,
                flipud=cfg.flipud,
                mosaic=cfg.mosaic,
                close_mosaic=cfg.close_mosaic,
                erasing=cfg.erasing,
                mixup=cfg.mixup,
                cutmix=cfg.cutmix,
                copy_paste=cfg.copy_paste,
                auto_augment=cfg.auto_augment,
            )
        )

    # Optional training parameters.
    if getattr(cfg, "freeze", None) is not None:
        train_kwargs["freeze"] = cfg.freeze

    if getattr(cfg, "simplify", None) is not None:
        train_kwargs["simplify"] = cfg.simplify

    if getattr(cfg, "retina_masks", None) is not None:
        train_kwargs["retina_masks"] = cfg.retina_masks

    print("[INFO] Training model...")

    # Suppress repetitive TIFF and metadata warnings while preserving
    # relevant training output.
    noisy_patterns = [
        r".*TIFFReadDirectory.*Unknown field.*",
        r".*tiff.*tag.*",
        r".*warning.*metadata.*",
        r".*EXIF.*",
    ]

    with filter_stderr(noisy_patterns):
        model.train(**train_kwargs)

    print("=" * 80)
    print("YOLO TRAINING COMPLETED")
    print("=" * 80)

    # Retrieve the actual directory used by Ultralytics to store the run.
    save_dir = Path(
        getattr(
            model.trainer,
            "save_dir",
            "",
        )
    )

    print(
        "[INFO] Ultralytics save_dir:",
        save_dir,
    )

    # Export training metrics from results.csv to TensorBoard.
    results_csv = save_dir / "results.csv"

    if results_csv.exists():
        tb_dir = save_dir / "tensorboard"

        yolo_csv_to_tensorboard(
            results_csv,
            tb_dir,
            prefix="yolo",
        )
    else:
        print(
            "[WARN] results.csv was not found at:",
            results_csv,
        )

    # ---------------------------
    # Optional post-training validation diagnostic
    # ---------------------------
    if getattr(cfg, "post_val_conf", None) is not None:
        print(
            f"[DIAG] Validation diagnostic "
            f"(conf={cfg.post_val_conf})"
        )

        model.val(
            data=str(data_yaml),
            imgsz=cfg.img_size,
            conf=cfg.post_val_conf,
            iou=getattr(
                cfg,
                "post_val_iou",
                0.7,
            ),
            batch=getattr(
                cfg,
                "post_val_batch",
                1,
            ),
            device=cfg.device,
            workers=0,  # Windows-safe setting.
        )

    return save_dir