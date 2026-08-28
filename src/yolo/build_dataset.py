# src/yolo/build_dataset.py

from __future__ import annotations

import os

# IMPORTANT: This environment variable must be configured before importing
# OpenCV to suppress TIFF-related warnings emitted by the C++ backend.
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

import random
import shutil
from pathlib import Path

import pandas as pd

try:
    import cv2

    # The OpenCV logging API and level identifiers depend on the installed
    # version.
    try:
        cv2.setLogLevel(3)  # Level 3 corresponds to ERROR in recent builds.
    except Exception:
        pass
except Exception:
    # Direct TIFF copying remains available when OpenCV is unavailable.
    cv2 = None


from src.utils.paths import get_data_paths
from src.config.yolo import YoloExperimentConfig


def _ensure_empty_dir(p: Path) -> None:
    if p.exists():
        shutil.rmtree(p)

    p.mkdir(parents=True, exist_ok=True)


def _make_class_remap(
    include_classes: list[int],
) -> dict[int, int]:
    """
    Remap the selected original class identifiers to contiguous identifiers
    in the range ``[0, nc - 1]``.

    Classes are assigned according to the ascending order of their original
    identifiers.
    """
    include_sorted = list(include_classes)
    include_sorted.sort()

    return {
        old: new
        for new, old in enumerate(include_sorted)
    }


def _filter_and_remap_label_file(
    src_lbl: Path,
    dst_lbl: Path,
    keep_classes: list[int],
    remap: dict[int, int],
) -> None:
    """
    Filter a YOLO annotation file by class and remap the retained class
    identifiers to a contiguous label space.

    An output annotation file is created for every image, including images
    for which no annotations remain after filtering.
    """
    keep_set = set(keep_classes)
    out_lines = []

    with src_lbl.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()

            if not parts:
                continue

            cls = int(float(parts[0]))

            if cls not in keep_set:
                continue

            cls_new = remap[cls]
            out_lines.append(
                " ".join([str(cls_new)] + parts[1:])
            )

    # Preserve one annotation file per image, including empty annotations.
    dst_lbl.write_text(
        "\n".join(out_lines),
        encoding="utf-8",
    )


def _copy_or_convert_image(
    src_tif: Path,
    dst_dir: Path,
    fmt: str,
) -> Path:
    """
    Copy or convert a source TIFF image.

    Supported output formats:

    - ``fmt="tif"``: copy the original TIFF file.
    - ``fmt="png"``: read the TIFF image and write it as PNG. This option
      requires OpenCV.

    Returns:
        Path to the generated output image.
    """
    fmt = fmt.lower()

    if fmt not in ("tif", "png"):
        raise ValueError(
            f"Invalid image_copy_format: {fmt}. "
            "Expected 'tif' or 'png'."
        )

    if fmt == "tif":
        dst = dst_dir / src_tif.name
        shutil.copy2(src_tif, dst)

        return dst

    # Convert the TIFF image to PNG.
    if cv2 is None:
        raise RuntimeError(
            "OpenCV is unavailable, so TIFF-to-PNG conversion cannot be "
            "performed. Install opencv-python or use fmt='tif'."
        )

    dst = dst_dir / f"{src_tif.stem}.png"
    img = cv2.imread(
        str(src_tif),
        cv2.IMREAD_COLOR,
    )

    if img is None:
        raise RuntimeError(
            f"Failed to read TIFF image with OpenCV: {src_tif}"
        )

    ok = cv2.imwrite(str(dst), img)

    if not ok:
        raise RuntimeError(
            f"Failed to write PNG image: {dst}"
        )

    return dst


def build_yolo_dataset(
    cfg: YoloExperimentConfig,
) -> Path:
    """
    Build a YOLO dataset under:

        data/derived/yolo/<build_name>

    Source data:

    - Master index: ``data/interim/index/sn8_index.csv``.
    - Images: pre-event TIFF files referenced by ``row["image_path"]``.
    - Normalized annotations:
      ``data/interim/annotations_normalized/<aoi_short>/<image_id>.txt``.

    The dataset builder supports class filtering, remapping to contiguous
    Ultralytics class identifiers, and either direct TIFF copying or PNG
    conversion.

    Args:
        cfg:
            YOLO experiment configuration.

    Returns:
        Path to the generated YOLO dataset directory.
    """
    paths = get_data_paths(
        cfg_data_root(cfg)
    )
    index_csv = paths.master_index_csv

    if not index_csv.exists():
        raise FileNotFoundError(
            f"Master index not found: {index_csv}. "
            "Run create_master_csv before building the YOLO dataset."
        )

    df = pd.read_csv(index_csv)

    # Retain only samples from the configured AOIs.
    df = df[
        df["aoi_short"].isin(cfg.use_aois)
    ].copy()

    if df.empty:
        raise ValueError(
            "No rows were found in sn8_index.csv for "
            f"use_aois={cfg.use_aois}"
        )

    # Resolve the normalized annotation directory.
    norm_root = (
        paths.interim
        / "annotations_normalized"
    )

    if not norm_root.exists():
        raise FileNotFoundError(
            f"Normalized annotation directory not found: {norm_root}. "
            "Run the annotation normalization step before building "
            "the YOLO dataset."
        )

    # Initialize the derived YOLO dataset directory.
    yolo_dst = (
        paths.derived
        / "yolo"
        / cfg.yolo_build_name
    )
    _ensure_empty_dir(yolo_dst)

    for split in ["train", "val"]:
        (
            yolo_dst
            / "images"
            / split
        ).mkdir(
            parents=True,
            exist_ok=True,
        )
        (
            yolo_dst
            / "labels"
            / split
        ).mkdir(
            parents=True,
            exist_ok=True,
        )

    print(
        f"[OK] YOLO directory structure created at: {yolo_dst}"
    )

    # ---------------------------
    # Sample collection
    # ---------------------------
    samples: list[tuple[Path, Path, str]] = []
    # Each entry contains:
    # (image_path_tif, label_path_txt, aoi_short)

    # Applying deterministic sorting provides a reproducible global order
    # and allows use_aois to be used for AOI-specific debugging.
    df = df.sort_values(
        ["aoi_short", "image_id"]
    ).reset_index(drop=True)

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
            (tif_path, lbl_path, aoi_short)
        )

    print(
        f"[INFO] Valid samples: {len(samples)}"
    )

    if len(samples) == 0:
        raise RuntimeError(
            "No valid samples were found. Verify that the normalized "
            "annotations have been generated."
        )

    # ---------------------------
    # Deterministic train/validation split
    # ---------------------------
    random.seed(cfg.seed)
    random.shuffle(samples)

    n_val = int(
        len(samples) * cfg.val_ratio
    )
    val_samples = samples[:n_val]
    train_samples = samples[n_val:]

    print(
        f"[INFO] Train: {len(train_samples)} | "
        f"Validation: {len(val_samples)}"
    )

    # ---------------------------
    # Class filtering and contiguous remapping
    # ---------------------------
    include_classes = list(cfg.include_classes)
    class_names = dict(cfg.class_names)
    

    # Map the selected classes to contiguous identifiers.
    remap = _make_class_remap(include_classes)

    # Build the contiguous class-name mapping required by data.yaml.
    names_contiguous = {remap[k]: class_names[k] for k in include_classes}

    # ---------------------------
    # Image and annotation generation
    # ---------------------------
    def copy_sample(
        sample: tuple[Path, Path, str],
        split: str,
    ) -> None:
        """
        Copy or convert one image and generate its corresponding
        filtered annotation file.
        """
        img_path_tif, src_lbl, aoi_short = sample

        # Copy or convert the source image.
        dst_img_dir = (
            yolo_dst
            / "images"
            / split
        )
        out_img = _copy_or_convert_image(
            img_path_tif,
            dst_img_dir,
            cfg.image_copy_format,
        )

        # Use the output image stem for the corresponding annotation file.
        dst_lbl = (
            yolo_dst
            / "labels"
            / split
            / f"{out_img.stem}.txt"
        )
        _filter_and_remap_label_file(
            src_lbl,
            dst_lbl,
            include_classes,
            remap,
        )

    for s in train_samples:
        copy_sample(s, "train")

    for s in val_samples:
        copy_sample(s, "val")

    print(
        "[OK] Images and annotation files generated"
    )

    # ---------------------------
    # YOLO dataset configuration
    # ---------------------------
    names_block = "\n".join(
        [
            f"  {i}: {names_contiguous[i]}"
            for i in sorted(names_contiguous)
        ]
    )

    data_yaml = f"""path: {yolo_dst.as_posix()}

train: images/train
val: images/val

names:
{names_block}
"""

    (
        yolo_dst
        / "data.yaml"
    ).write_text(
        data_yaml,
        encoding="utf-8",
    )

    print(
        "[OK] data.yaml created"
    )

    # ---------------------------
    # Final one-to-one image/annotation verification
    # ---------------------------
    def check_split(split: str):
        """
        Verify that every image has exactly one corresponding annotation
        file and that no unmatched annotation files are present.
        """
        img_dir = (
            yolo_dst
            / "images"
            / split
        )
        lbl_dir = (
            yolo_dst
            / "labels"
            / split
        )

        imgs = {
            p.stem
            for p in img_dir.iterdir()
            if p.is_file()
        }
        lbls = {
            p.stem
            for p in lbl_dir.glob("*.txt")
        }

        if imgs != lbls:
            # Include a limited set of mismatched filenames to facilitate
            # dataset integrity diagnostics.
            only_img = list(
                imgs - lbls
            )[:5]
            only_lbl = list(
                lbls - imgs
            )[:5]

            raise AssertionError(
                f"Image/annotation mismatch in split '{split}'. "
                f"Images without annotations: {only_img} | "
                f"Annotations without images: {only_lbl}"
            )

        print(
            f"[OK] {split}: {len(imgs)} samples verified"
        )

    check_split("train")
    check_split("val")

    print("=" * 80)
    print("YOLO DATASET READY")
    print("=" * 80)
    print(f"Dataset: {yolo_dst}")
    print(f"AOIs: {cfg.use_aois}")
    print(
        f"Image format: {cfg.image_copy_format}"
    )
    print(
        f"Included original classes: {include_classes}"
    )
    print(f"Class remapping: {remap}")
    print(
        f"Contiguous class names: {names_contiguous}"
    )

    return yolo_dst


def cfg_data_root(
    cfg: YoloExperimentConfig,
) -> str | Path:
    """
    Resolve the project data root from the experiment configuration.

    This helper allows a configurable ``data_root`` field to be introduced
    while preserving ``"data"`` as the default location.

    Args:
        cfg:
            YOLO experiment configuration.

    Returns:
        Configured data-root path or the default ``"data"`` directory.
    """
    return getattr(
        cfg,
        "data_root",
        "data",
    )