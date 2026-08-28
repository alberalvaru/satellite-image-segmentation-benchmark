from __future__ import annotations

from pathlib import Path

import pandas as pd
import random

from src.yolo.build_dataset import build_yolo_dataset
from src.yolo.train_yolo import train_yolo
from src.yolo.evaluator import (
    evaluate_yolo_checkpoints,
    cleanup_checkpoints,
)
from src.yolo.qc import generate_yolo_qc
from src.utils.paths import get_data_paths


def _build_val_samples_from_yolo_dataset(
    yolo_dst: Path,
    cfg,
) -> list[dict]:
    """
    Reconstruct the validation samples using the exact split procedure
    implemented in ``build_yolo_dataset.py``.

    The reconstructed samples include the original project metadata
    required for evaluation and quality-control visualization.

    Identifier conventions:

    - ``image_id`` is a sequential integer used for COCO evaluation.
    - ``source_image_id`` is the original project identifier used for
      quality control and cross-pipeline visual comparison.

    Args:
        yolo_dst:
            Path to the derived YOLO dataset.
        cfg:
            YOLO experiment n.

    Returns:
        Validation sample metadata matching the derived YOLO validation
        split.
    """
    paths = get_data_paths(
        getattr(cfg, "data_root", "data")
    )
    index_csv = paths.master_index_csv
    norm_root = (
        paths.interim
        / "annotations_normalized"
    )

    if not index_csv.exists():
        raise FileNotFoundError(
            f"Master index file not found: {index_csv}"
        )

    if not norm_root.exists():
        raise FileNotFoundError(
            f"Normalized annotation directory not found: {norm_root}"
        )

    df = pd.read_csv(index_csv)

    # Apply the same AOI filtering used by the YOLO dataset builder.
    df = df[
        df["aoi_short"].isin(cfg.use_aois)
    ].copy()

    if df.empty:
        raise RuntimeError(
            f"No rows were found for use_aois={cfg.use_aois}"
        )

    df = df.sort_values(
        ["aoi_short", "image_id"]
    ).reset_index(drop=True)

    # Collect valid samples using the same filtering criteria as the
    # dataset builder.
    samples = []

    for _, row in df.iterrows():
        aoi_short = str(row["aoi_short"])
        image_id = str(row["image_id"])
        tif_path = Path(row["image_path"])

        lbl_path = (
            norm_root
            / aoi_short
            / f"{image_id}.txt"
        )

        if not tif_path.exists():
            continue

        if not lbl_path.exists():
            continue

        samples.append(
            {
                "source_image_path": tif_path,
                "source_label_path": lbl_path,
                "aoi_short": aoi_short,
                "source_image_id": image_id,
            }
        )

    if len(samples) == 0:
        raise RuntimeError(
            "No valid samples were found while reconstructing "
            "the YOLO validation split"
        )

    # Reproduce the dataset builder split exactly.
    rng = random.Random(cfg.seed)
    rng.shuffle(samples)

    n_val = int(
        len(samples) * cfg.val_ratio
    )
    val_samples_raw = samples[:n_val]

    # Resolve the corresponding paths in the derived YOLO dataset.
    out = []

    for coco_image_id, s in enumerate(
        val_samples_raw,
        start=1,
    ):
        src_img = Path(s["source_image_path"])
        aoi_short = s["aoi_short"]
        source_image_id = s["source_image_id"]

        if str(cfg.image_copy_format).lower() == "png":
            img_name = f"{src_img.stem}.png"
            lbl_name = f"{src_img.stem}.txt"
        else:
            img_name = src_img.name
            lbl_name = f"{src_img.stem}.txt"

        img_path = (
            yolo_dst
            / "images"
            / "val"
            / img_name
        )
        lbl_path = (
            yolo_dst
            / "labels"
            / "val"
            / lbl_name
        )

        if not img_path.exists():
            raise FileNotFoundError(
                f"Expected derived validation image not found: {img_path}"
            )

        if not lbl_path.exists():
            raise FileNotFoundError(
                f"Expected derived validation annotation not found: "
                f"{lbl_path}"
            )

        out.append(
            {
                "image_path": img_path,
                "label_path": lbl_path,
                # Sequential integer used by COCO evaluation.
                "image_id": coco_image_id,
                # Original project identifier.
                "source_image_id": source_image_id,
                "aoi_short": aoi_short,
                "source_image_path": src_img,
            }
        )

    if len(out) == 0:
        raise RuntimeError(
            "The reconstructed validation sample list is empty"
        )

    return out


def run_yolo_instseg(cfg):
    """
    Run the complete YOLO instance segmentation experiment pipeline.

    The pipeline performs the following steps:

    1. Build the derived YOLO dataset.
    2. Reconstruct the validation split for evaluation and quality control.
    3. Train the configured YOLO model.
    4. Evaluate periodic checkpoints and select the best checkpoint using
       bounding-box mAP50-95.
    5. Remove redundant checkpoints and update the stable ``best.pt`` alias.
    6. Generate visual quality-control outputs using the final best
       checkpoint.

    Args:
        cfg:
            YOLO instance segmentation experiment configuration.

    Returns:
        Dictionary containing the dataset directory, training directory,
        selected checkpoints, and checkpoint evaluation results.
    """
    # 1) Build the derived YOLO dataset.
    yolo_dst = build_yolo_dataset(cfg)

    # 2) Reconstruct the validation split for evaluation and quality control.
    val_samples = _build_val_samples_from_yolo_dataset(
        yolo_dst,
        cfg,
    )

    # 3) Train the configured YOLO model.
    train_dir = train_yolo(cfg)

    # 4) Evaluate periodic checkpoints and select the best model using
    # bounding-box mAP50-95.
    best_ckpt, last_ckpt, results = evaluate_yolo_checkpoints(
        cfg=cfg,
        train_dir=train_dir,
        val_samples=val_samples,
    )

    # 5) Remove redundant checkpoints and update the best.pt alias.
    cleanup_checkpoints(
        weights_dir=train_dir / "weights",
        best_ckpt=best_ckpt,
        last_ckpt=last_ckpt,
    )

    # Use the stable best.pt alias after checkpoint cleanup.
    best_alias = (
        train_dir
        / "weights"
        / "best.pt"
    )

    if not best_alias.exists():
        raise FileNotFoundError(
            "The best-checkpoint alias was not found after checkpoint "
            f"cleanup: {best_alias}"
        )

    # 6) Generate quality-control outputs using the final best checkpoint.
    generate_yolo_qc(
        cfg=cfg,
        weights_path=best_alias,
        val_samples=val_samples,
        out_dir=train_dir / "qc_best",
    )

    return {
        "dataset_dir": yolo_dst,
        "train_dir": train_dir,
        "best_ckpt": best_ckpt,
        "best_pt": best_alias,
        "last_ckpt": last_ckpt,
        "results": results,
    }