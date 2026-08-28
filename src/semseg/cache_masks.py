# src/semseg/cache_masks.py

from __future__ import annotations

import os

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.semseg.rasterize import yolo_txt_to_class_mask


def cache_masks_for_split(
    df: pd.DataFrame,
    cfg,
    paths,
    split_name: str,
    force: bool = False,
) -> Path:
    """
    Generate and cache semantic segmentation masks for a dataset split.

    Class masks contain integer identifiers in the range ``[0, C - 1]``
    and are written to:

        data/derived/semseg/masks/<split_name>/*.png

    Each mask is stored as a single-channel PNG file containing class
    identifiers such as ``{0, 1, 2, ...}``.

    Args:
        df:
            DataFrame containing the image metadata for the selected split.
        cfg:
            Semantic segmentation configuration.
        paths:
            Project data-path configuration.
        split_name:
            Name of the dataset split associated with the cached masks.
        force:
            Whether to remove existing masks and regenerate the complete
            split.

    Returns:
        Path to the directory containing the cached masks.
    """
    out_dir = (
        paths.derived
        / "semseg"
        / "masks"
        / split_name
    )
    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    norm_root = (
        paths.interim
        / "annotations_normalized"
    )

    if not norm_root.exists():
        raise FileNotFoundError(
            f"Normalized annotation directory not found: {norm_root}. "
            "Run the annotation normalization step before caching masks."
        )

    if force:
        # Remove all existing masks for the selected split before
        # regenerating the cache.
        for p in out_dir.glob("*.png"):
            p.unlink(missing_ok=True)

    n_ok = 0
    n_skip = 0

    # Apply deterministic ordering to ensure reproducible cache generation.
    df = df.sort_values(
        ["aoi_short", "image_id"]
    ).reset_index(drop=True)

    for _, row in df.iterrows():
        aoi = str(row["aoi_short"])
        image_id = str(row["image_id"])

        tif_path = Path(row["image_path"])
        txt_path = (
            norm_root
            / aoi
            / f"{image_id}.txt"
        )

        # Use a deterministic, collision-resistant output filename.
        out_mask = (
            out_dir
            / f"{aoi}__{image_id}.png"
        )

        if out_mask.exists() and not force:
            n_skip += 1
            continue

        img = cv2.imread(
            str(tif_path),
            cv2.IMREAD_COLOR,
        )

        if img is None:
            # Mask generation requires the source image dimensions.
            # Skip the sample when the image cannot be read.
            continue

        H, W = img.shape[:2]

        mask_np = yolo_txt_to_class_mask(
            txt_path=txt_path,
            H=H,
            W=W,
            txt_to_semseg=cfg.txt_to_semseg,
            draw_order=(0, 1),  # Draw buildings first, followed by roads.
        )

        # Restrict mask values to the configured class-ID range.
        mask_np = np.clip(
            mask_np,
            0,
            cfg.num_classes - 1,
        ).astype(np.uint8)

        cv2.imwrite(
            str(out_mask),
            mask_np,
        )
        n_ok += 1

    print(
        f"[CACHE] masks/{split_name}: "
        f"generated={n_ok}, "
        f"already_present={n_skip}, "
        f"output={out_dir}"
    )

    return out_dir