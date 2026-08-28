# src/rt/build_dataset.py
from __future__ import annotations

import os
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import cv2
import json
import random
import shutil
from pathlib import Path

import pandas as pd


from src.config.rt import RFDetrSegConfig
from src.utils.paths import get_data_paths
from src.utils.coco_export import export_to_coco


def _ensure_empty_dir(p: Path) -> None:
    if p.exists():
        shutil.rmtree(p)
    p.mkdir(parents=True, exist_ok=True)


def _copy_or_convert_image(src_tif: Path, dst_dir: Path, fmt: str, size: int) -> Path:
    """
    Copy or convert an image and resize it to size x size.

    - fmt='tif': write a resized TIFF.
    - fmt='png': write a resized PNG.

    OpenCV is used instead of PIL because TIFF read/write is reliable in the
    project pipeline, while PIL can fail with some TIFF files on Windows.
    """
    fmt = fmt.lower()
    if fmt not in ("tif", "png"):
        raise ValueError(f"Invalid image_copy_format: {fmt}")
    if size <= 0:
        raise ValueError(f"Invalid size: {size}")

    if cv2 is None:
        raise RuntimeError(
            "cv2 is unavailable; the RF-DETR builder needs OpenCV to read and resize TIFF files"
        )

    img = cv2.imread(str(src_tif), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Could not read TIFF with cv2: {src_tif}")

    if img.shape[0] != size or img.shape[1] != size:
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)

    if fmt == "png":
        dst = dst_dir / f"{src_tif.stem}.png"
    else:
        dst = dst_dir / f"{src_tif.stem}.tif"

    ok = cv2.imwrite(str(dst), img)
    if not ok:
        raise RuntimeError(f"Could not write output image: {dst}")

    if not dst.exists():
        raise RuntimeError(f"Output file was not created: {dst}")

    return dst

def _make_coco_category_mapping(include_classes: list[int], class_names: dict[int, str]):
    include_sorted = sorted(include_classes)
    txt2coco = {txt_cls: i + 1 for i, txt_cls in enumerate(include_sorted)}
    categories = [
        {
            "id": txt2coco[txt_cls],
            "name": class_names[txt_cls],
            "supercategory": "object",
        }
        for txt_cls in include_sorted
    ]
    return txt2coco, categories


def _apply_max_images_per_aoi(df: pd.DataFrame, max_images_per_aoi: int | None) -> pd.DataFrame:
    if max_images_per_aoi is None:
        return df
    parts = []
    for aoi_short, g in df.groupby("aoi_short", sort=True):
        g = g.sort_values(["image_id"]).head(max_images_per_aoi)
        parts.append(g)
    if not parts:
        return df.iloc[0:0].copy()
    return pd.concat(parts, ignore_index=True)


def _verify_split(split_dir: Path, expected_exts: tuple[str, ...] = (".tif", ".png", ".jpg", ".jpeg")) -> None:
    ann_json = split_dir / "_annotations.coco.json"
    if not ann_json.exists():
        raise FileNotFoundError(f"Annotation file not found: {ann_json}")

    data = json.loads(ann_json.read_text(encoding="utf-8"))

    files_on_disk = {
        p.name for p in split_dir.iterdir()
        if p.is_file() and p.suffix.lower() in expected_exts
    }
    files_in_json = {im["file_name"] for im in data.get("images", [])}

    if files_on_disk != files_in_json:
        only_disk = list(files_on_disk - files_in_json)[:5]
        only_json = list(files_in_json - files_on_disk)[:5]
        raise AssertionError(
            f"Mismatch in {split_dir.name}. Only on disk: {only_disk} | Only in JSON: {only_json}"
        )

    widths = {int(im["width"]) for im in data.get("images", [])}
    heights = {int(im["height"]) for im in data.get("images", [])}
    if len(widths) != 1 or len(heights) != 1:
        raise AssertionError(f"{split_dir.name}: JSON contains mixed image sizes")


def build_rf_dataset(cfg: RFDetrSegConfig) -> Path:
    """
    Build the derived RF-DETR segmentation dataset in COCO format.

    Final structure (shared cache rewritten when the builder runs):
        data/derived/rt/
            train/
                _annotations.coco.json
                *.png / *.tif
            valid/
                _annotations.coco.json
                *.png / *.tif
    """
    paths = get_data_paths(cfg_data_root(cfg))
    index_csv = paths.master_index_csv

    if not index_csv.exists():
        raise FileNotFoundError(f"Index not found: {index_csv}. Run create_master_csv first.")

    df = pd.read_csv(index_csv)

    # Filter by short AOI names.
    df = df[df["aoi_short"].isin(cfg.use_aois)].copy()
    if df.empty:
        raise ValueError(f"No hay filas en sn8_index.csv para use_aois={cfg.use_aois}")

    # Optionally limit the number of images per AOI.
    df = _apply_max_images_per_aoi(df, cfg.max_images_per_aoi)

    # Locate normalized labels.
    norm_root = paths.interim / "annotations_normalized"
    if not norm_root.exists():
        raise FileNotFoundError(f"No existe {norm_root}. Ejecuta el normalizador de anotaciones primero.")

    # The derived cache is shared across runs.
    rt_dst = paths.derived / "rt"
    _ensure_empty_dir(rt_dst)
    train_dir = rt_dst / "train"
    valid_dir = rt_dst / "valid"
    train_dir.mkdir(parents=True, exist_ok=True)
    valid_dir.mkdir(parents=True, exist_ok=True)

    print(f"[OK] RF-DETR dataset structure created at: {rt_dst}")

    # Collect valid samples.
    df = df.sort_values(["aoi_short", "image_id"]).reset_index(drop=True)

    samples: list[tuple[Path, Path, str, str]] = []  # image, label, AOI, image ID

    for _, row in df.iterrows():
        aoi_short = str(row["aoi_short"])
        image_id = str(row["image_id"])
        tif_path = Path(row["image_path"])
        lbl_path = norm_root / aoi_short / f"{image_id}.txt"

        if not tif_path.exists():
            continue
        if not lbl_path.exists():
            continue

        samples.append((tif_path, lbl_path, aoi_short, image_id))

    print(f"[INFO] Valid samples: {len(samples)}")
    if len(samples) == 0:
        raise RuntimeError("No valid samples found. Did you generate annotations_normalized?")

    # Create a deterministic split.
    random.seed(cfg.seed)
    random.shuffle(samples)

    n_val = int(len(samples) * cfg.val_ratio)
    valid_samples = samples[:n_val]
    train_samples = samples[n_val:]

    print(f"[INFO] Train: {len(train_samples)} | Valid: {len(valid_samples)}")

    txt2coco, categories = _make_coco_category_mapping(cfg.include_classes, cfg.class_names)

    next_image_id = 1

    def materialize_split(split_samples, split_dir: Path, split_name: str):
        nonlocal next_image_id
        export_samples = []

        for k, (tif_path, src_lbl, aoi_short, image_id) in enumerate(split_samples, start=1):

            out_img = _copy_or_convert_image(
                tif_path,
                split_dir,
                cfg.image_copy_format,
                cfg.img_size,
            )

            export_samples.append(
                {
                    "image_path": out_img,
                    "label_path": src_lbl,
                    "image_id": next_image_id,
                    "aoi_short": aoi_short,
                    "source_image_id": image_id,
                }
            )
            next_image_id += 1

        return export_samples

    train_export_samples = materialize_split(train_samples, train_dir, "train")
    valid_export_samples = materialize_split(valid_samples, valid_dir, "valid")

    print(f"[OK] Images materialized and resized to {cfg.img_size}x{cfg.img_size}")

    export_to_coco(
        cfg=cfg,
        samples=train_export_samples,
        out_path=train_dir / "_annotations.coco.json",
        split_name="train",
        txt_class_to_coco_category=txt2coco,
        categories=categories,
    )

    export_to_coco(
        cfg=cfg,
        samples=valid_export_samples,
        out_path=valid_dir / "_annotations.coco.json",
        split_name="valid",
        txt_class_to_coco_category=txt2coco,
        categories=categories,
    )

    print("[OK] COCO JSON files generated")

    _verify_split(train_dir)
    _verify_split(valid_dir)

    print("=" * 80)
    print("RF-DETR SEG DATASET READY")
    print("=" * 80)
    print(f"Dataset cache: {rt_dst}")
    print(f"AOIs: {cfg.use_aois}")
    print(f"Formato imágenes: {cfg.image_copy_format}")
    print(f"Tamaño final: {cfg.img_size}x{cfg.img_size}")
    print(f"Clases incluidas (orig): {cfg.include_classes}")
    print(f"txt -> COCO: {txt2coco}")
    print(f"Categories: {categories}")
    return rt_dst


def cfg_data_root(cfg: RFDetrSegConfig) -> str | Path:
    return getattr(cfg, "data_root", "data")


# Backward-compatible name for existing callers and cached scripts.
build_rt_dataset = build_rf_dataset