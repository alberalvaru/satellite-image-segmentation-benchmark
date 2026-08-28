# src/yolo/qc.py

from __future__ import annotations

import random
import re
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

# Keep this import as the single integration point for the visualization helper.
from src.utils.tif_visualizer import tif_to_png_visualizer
from src.yolo.yolo_inference_txt import result_to_yolo_seg_txt
from src.yolo.yolo_inference_coco_results import (
    _move_cfg_device_for_yolo,
)


# -----------------------------------------------------------------------------
# Helper functions
# -----------------------------------------------------------------------------


def _guess_aoi_from_path_or_name(
    p: Path,
) -> str:
    """
    Recover the AOI identifier from a path or filename.

    Args:
        p:
            Input path.

    Returns:
        AOI identifier when recognized, otherwise ``"unknown"``.
    """
    lower = str(p).lower()

    for aoi in (
        "germany",
        "louisiana_east",
        "louisiana_west",
    ):
        if aoi in lower:
            return aoi

    return "unknown"


def _guess_source_image_id_from_stem(
    stem: str,
) -> int:
    """
    Attempt to recover the original image identifier from a filename stem.

    Strategy:

    - Extract all numeric substrings.
    - Use the last numeric substring as the image identifier.
    - Return a very large sorting key when no numeric component exists.

    Args:
        stem:
            Filename stem.

    Returns:
        Recovered image identifier or a large fallback value.
    """
    nums = re.findall(r"\d+", stem)

    if not nums:
        return 10**18

    return int(nums[-1])


def _canonicalize_val_samples(
    val_samples: list[dict],
) -> list[dict]:
    """
    Reorder validation samples using project metadata.

    Samples are sorted according to:

    1. ``aoi_short``
    2. ``source_image_id``

    This ensures deterministic ordering and allows seed-based sampling
    to remain comparable across different benchmarking pipelines.

    Args:
        val_samples:
            Validation sample metadata.

    Returns:
        Canonically ordered validation samples.
    """
    enriched: list[dict] = []

    for sample in val_samples:
        image_path = Path(sample["image_path"])
        stem = image_path.stem

        aoi_short = str(
            sample.get("aoi_short")
            or _guess_aoi_from_path_or_name(image_path)
        )

        source_image_id = sample.get(
            "source_image_id",
            None,
        )

        if source_image_id is None:
            source_image_id = (
                _guess_source_image_id_from_stem(stem)
            )

        enriched.append(
            {
                **sample,
                "aoi_short": aoi_short,
                "source_image_id": int(source_image_id),
            }
        )

    enriched.sort(
        key=lambda s: (
            str(s["aoi_short"]),
            int(s["source_image_id"]),
        )
    )

    return enriched


def _copy_image_as_png(
    src_img: Path,
    dst_png: Path,
) -> Path:
    """
    Copy or convert an image to PNG format for quality-control
    visualization.

    TIFF, PNG, and JPEG images are supported through OpenCV decoding.

    Args:
        src_img:
            Source image path.
        dst_png:
            Destination PNG path.

    Returns:
        Path to the generated PNG image.
    """
    dst_png.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    img = cv2.imread(
        str(src_img),
        cv2.IMREAD_COLOR,
    )

    if img is None:
        raise RuntimeError(
            f"Unable to read image for quality-control visualization: "
            f"{src_img}"
        )

    ok = cv2.imwrite(
        str(dst_png),
        img,
    )

    if not ok:
        raise RuntimeError(
            f"Unable to write quality-control PNG image: {dst_png}"
        )

    return dst_png


# -----------------------------------------------------------------------------
# Main quality-control generation
# -----------------------------------------------------------------------------


@torch.no_grad()
def generate_yolo_qc(
    cfg,
    weights_path: Path,
    val_samples: list[dict],
    out_dir: Path,
    n_samples: int = 15,
    conf_thres: float | None = None,
) -> None:
    """
    Generate visual quality-control outputs for YOLO instance
    segmentation experiments.

    Inputs
    ------
    weights_path:
        YOLO checkpoint used for inference.

    val_samples:
        Validation samples following the format:

        {
            "image_path": Path | str,
            "label_path": Path | str,
            "image_id": int,
        }

    Outputs
    -------
    For each selected sample:

    - ``__img.png``: original image.
    - ``__gt.png``: image with ground-truth annotations.
    - ``__pred.png``: image with predicted annotations.

    Additional output:

    - ``latency_per_sample.csv``

      Contains one row per sample and a final summary row containing
      the mean value of ``result.speed["inference"]``, which corresponds
      to the per-image inference latency reported by Ultralytics.

    Args:
        cfg:
            YOLO experiment configuration.
        weights_path:
            Path to the YOLO checkpoint.
        val_samples:
            Validation sample metadata.
        out_dir:
            Output directory for quality-control artifacts.
        n_samples:
            Number of validation samples to visualize.
        conf_thres:
            Confidence threshold used during inference.

    Returns:
        None.
    """
    out_dir = Path(out_dir)

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    if len(val_samples) == 0:
        raise RuntimeError(
            "generate_yolo_qc received an empty validation sample list"
        )

    device = _move_cfg_device_for_yolo(cfg)

    conf_thres = float(
        conf_thres
        if conf_thres is not None
        else getattr(cfg, "conf_thres", 0.25)
    )

    min_points = int(
        getattr(cfg, "min_points_per_instance", 3)
    )

    # Load the YOLO model.
    model = YOLO(str(weights_path))

    # -----------------------------------------------------------------
    # Deterministic sample selection.
    # -----------------------------------------------------------------
    # Canonical ordering ensures that a fixed random seed selects
    # comparable samples across benchmarking pipelines.
    # -----------------------------------------------------------------

    rng = random.Random(cfg.seed)

    idxs = list(range(len(val_samples)))
    rng.shuffle(idxs)

    idxs = idxs[
        : min(n_samples, len(val_samples))
    ]

    tmp_pred_txt_dir = out_dir / "_tmp_pred_txt"

    tmp_pred_txt_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    latency_rows: list[dict] = []
    latency_values: list[float] = []

    for j, idx in enumerate(idxs):
        sample = val_samples[idx]

        image_path = Path(sample["image_path"])
        gt_txt = Path(sample["label_path"])

        # Original SpaceNet8 image identifier.
        image_id = str(
            sample.get(
                "source_image_id",
                sample.get(
                    "image_id",
                    image_path.stem,
                ),
            )
        )

        aoi = str(
            sample.get(
                "aoi_short",
                "unknown",
            )
        )

        stem = image_path.stem

        # ---------------------------------------------------------------------
        # 1) Run inference
        # ---------------------------------------------------------------------
        results = model(
            str(image_path),
            conf=conf_thres,
            verbose=False,
            device=device,
        )

        result = results[0]

        # Retrieve model-only latency reported by Ultralytics.
        # Use the structured result instead of parsing console output.
        speed = getattr(result, "speed", {}) or {}

        inference_ms = float(
            speed.get(
                "inference",
                float("nan"),
            )
        )

        latency_values.append(inference_ms)

        latency_rows.append(
            {
                "sample_order": j,
                "dataset_idx": int(idx),
                "image_id": image_id,
                "image_stem": stem,
                "inference_ms": inference_ms,
                "preprocess_ms": float(
                    speed.get(
                        "preprocess",
                        float("nan"),
                    )
                ),
                "postprocess_ms": float(
                    speed.get(
                        "postprocess",
                        float("nan"),
                    )
                ),
            }
        )

        # ---------------------------------------------------------------------
        # 2) Export predictions to the shared YOLO-seg text format
        # ---------------------------------------------------------------------
        pred_txt = (
            tmp_pred_txt_dir
            / f"{j:02d}__{aoi}__{image_id}__pred.txt"
        )

        result_to_yolo_seg_txt(
            result=result,
            out_txt=pred_txt,
            conf_thres=conf_thres,
            min_points=min_points,
        )

        # ---------------------------------------------------------------------
        # 3) Export the original image as PNG
        # ---------------------------------------------------------------------
        img_png = (
            out_dir
            / f"{j:02d}__{aoi}__{image_id}__img.png"
        )

        _copy_image_as_png(
            image_path,
            img_png,
        )

        # ---------------------------------------------------------------------
        # 4) Ground-truth overlay
        # ---------------------------------------------------------------------
        # Create a copy of the original image and render the annotations
        # using the shared visualization helper.
        gt_base = (
            out_dir
            / f"{j:02d}__{aoi}__{image_id}__gt.png"
        )

        shutil.copy2(
            img_png,
            gt_base,
        )

        tif_to_png_visualizer(
            tif_path=gt_base,
            yolo_txt=gt_txt,
            out_dir=out_dir,
            delete_plain_if_annotated=True,
        )

        # ---------------------------------------------------------------------
        # 5) Prediction overlay
        # ---------------------------------------------------------------------
        pred_base = (
            out_dir
            / f"{j:02d}__{aoi}__{image_id}__pred.png"
        )

        shutil.copy2(
            img_png,
            pred_base,
        )

        tif_to_png_visualizer(
            tif_path=pred_base,
            yolo_txt=pred_txt,
            out_dir=out_dir,
            delete_plain_if_annotated=True,
        )

    # -------------------------------------------------------------------------
    # 6) Export latency measurements
    # -------------------------------------------------------------------------
    mean_inf = (
        float(np.nanmean(latency_values))
        if len(latency_values)
        else float("nan")
    )

    latency_rows.append(
        {
            "sample_order": "MEAN",
            "dataset_idx": "",
            "image_id": "",
            "image_stem": "",
            "inference_ms": mean_inf,
            "preprocess_ms": "",
            "postprocess_ms": "",
        }
    )

    latency_df = pd.DataFrame(
        latency_rows
    )

    latency_csv = (
        out_dir
        / "latency_per_sample.csv"
    )

    latency_df.to_csv(
        latency_csv,
        index=False,
        encoding="utf-8",
    )

    print(
        f"[OK] YOLO quality-control outputs generated in: {out_dir}"
    )

    print(
        f"[OK] Latency measurements saved to: {latency_csv}"
    )

    if len(latency_values):
        print(
            f"[OK] Mean inference latency: "
            f"{mean_inf:.3f} ms/image "
            f"across {len(latency_values)} samples"
        )