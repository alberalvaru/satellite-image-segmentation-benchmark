# src/utils/coco_export.py
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


# -----------------------------------------------------------------------------
# Config helpers
# -----------------------------------------------------------------------------

def _get_square_export_size(cfg) -> int:
    mode = getattr(cfg, "export_size_mode", "resize")
    if mode == "original":
        return int(getattr(cfg, "original_image_size", 1300))
    if mode == "resize":
        size = getattr(cfg, "resize_size", None)
        if size is None:
            raise ValueError("resize_size undefined")
        return int(size)
    raise ValueError(f"export_size_mode not valid: {mode}")


def _get_encoding(cfg) -> str:
    return str(getattr(cfg, "encoding", "utf-8"))


# -----------------------------------------------------------------------------
# Parse normalized YOLO-seg labels into COCO polygons in pixels.
# -----------------------------------------------------------------------------

def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _safe_int(x: Any, default: int) -> int:
    try:
        return int(x)
    except Exception:
        return default


def _parse_yolo_seg_label_file(
    label_path: str | Path,
    size: int,
    *,
    encoding: str = "utf-8",
    remove_duplicate_last_point: bool = True,
    clamp_coords: bool = True,
    min_points_per_instance: int = 3,
    txt_class_to_coco_category: dict[int, int] | None = None,
    ignore_invalid_polygons: bool = True,
) -> list[dict[str, Any]]:
    """
    Read a YOLO-seg text file and return intermediate instances for COCO export.

    Expected format per line:
        <class_id> <x1> <y1> <x2> <y2> ...
    with coordinates normalized to [0, 1].

    Returns elements containing:
        {
            "category_id": int,
            "segmentation": [x1, y1, x2, y2, ...]  # Pixels at the final size.
        }
    """
    label_path = Path(label_path)
    if txt_class_to_coco_category is None:
        # Project convention:
        # txt: 0=building, 1=road
        # COCO categories: 1=building, 2=road
        txt_class_to_coco_category = {0: 1, 1: 2}

    if not label_path.exists():
        return []

    text = label_path.read_text(encoding=encoding).strip()
    if not text:
        return []

    instances: list[dict[str, Any]] = []

    for line_idx, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue

        parts = line.split()
        if len(parts) < 1 + 2 * min_points_per_instance:
            if ignore_invalid_polygons:
                continue
            raise ValueError(
                f"Invalid line in {label_path} (line {line_idx}): at least "
                f"{1 + 2 * min_points_per_instance} values expected, got {len(parts)}"
            )

        txt_cls = _safe_int(parts[0], default=-1)
        if txt_cls not in txt_class_to_coco_category:
            if ignore_invalid_polygons:
                continue
            raise ValueError(f"Class not supported in {label_path}: {txt_cls}")

        coords_raw = parts[1:]
        if len(coords_raw) % 2 != 0:
            if ignore_invalid_polygons:
                continue
            raise ValueError(f"Odd number of coordinates in {label_path} line {line_idx}")

        coords_norm = [float(v) for v in coords_raw]
        pts = [(coords_norm[i], coords_norm[i + 1]) for i in range(0, len(coords_norm), 2)]

        if remove_duplicate_last_point and len(pts) >= 2 and pts[0] == pts[-1]:
            pts = pts[:-1]

        if len(pts) < min_points_per_instance:
            if ignore_invalid_polygons:
                continue
            raise ValueError(
                f"Polygon with fewer than {min_points_per_instance} points in {label_path} line {line_idx}"
            )

        seg_px: list[float] = []
        for x_n, y_n in pts:
            x_px = x_n * size
            y_px = y_n * size
            if clamp_coords:
                # COCO uses pixels; allow [0, size] and clamp for robustness.
                x_px = _clamp(x_px, 0.0, float(size))
                y_px = _clamp(y_px, 0.0, float(size))
            seg_px.extend([float(x_px), float(y_px)])

        if len(seg_px) < 2 * min_points_per_instance:
            if ignore_invalid_polygons:
                continue
            raise ValueError(f"Empty/degenerate segmentation in {label_path} line {line_idx}")

        instances.append(
            {
                "category_id": int(txt_class_to_coco_category[txt_cls]),
                "segmentation": seg_px,
            }
        )

    return instances


# -----------------------------------------------------------------------------
# Geometry helpers
# -----------------------------------------------------------------------------

def _polygon_bbox_xywh(segmentation: list[float]) -> list[float]:
    xs = segmentation[0::2]
    ys = segmentation[1::2]
    x_min = min(xs)
    y_min = min(ys)
    x_max = max(xs)
    y_max = max(ys)
    return [float(x_min), float(y_min), float(x_max - x_min), float(y_max - y_min)]


def _polygon_area(segmentation: list[float]) -> float:
    """Area calculation using the shoelace formula."""
    xs = segmentation[0::2]
    ys = segmentation[1::2]
    n = len(xs)
    if n < 3:
        return 0.0

    area2 = 0.0
    for i in range(n):
        j = (i + 1) % n
        area2 += xs[i] * ys[j] - xs[j] * ys[i]
    return abs(area2) * 0.5


# -----------------------------------------------------------------------------
# Main exporter
# -----------------------------------------------------------------------------

def export_to_coco(
    cfg,
    samples: list[dict[str, Any]],
    out_path: str | Path,
    *,
    split_name: str | None = None,
    txt_class_to_coco_category: dict[int, int] | None = None,
    categories: list[dict[str, Any]] | None = None,
) -> Path:
    """
    Export a list of samples to a COCO instance segmentation JSON.

    Parameters
    ----------
    cfg:
        Experiment config. Used to obtain:
        - final export size (cfg.img_size or cfg.resize_size)
        - encoding
        - flags del parser si existen
    samples:
        List of dictionaries, each containing:
            {
                "image_path": str | Path,
                "label_path": str | Path | None,
                "image_id": int (optional)
            }
        If image_id is not provided, it will be assigned sequentially starting from 1.
    out_path:
        Path where the COCO JSON will be saved.
    split_name:
        Optional text for info.description.
    txt_class_to_coco_category:
        Mapping of original text classes to COCO category IDs.
        Default: {0: 1, 1: 2}
    categories:
        List of COCO categories. Default:
            [{id:1, name:'building'}, {id:2, name:'road'}]

    Important convention
    ---------------------
    YOLO-seg coordinates are normalized to [0, 1]. This exporter converts them
    to the final square size of the experiment (size x size). This allows the same
    set of source labels to be exported to 640, 768 or 1024
    without re-annotating.
    """
    size = _get_square_export_size(cfg)
    encoding = _get_encoding(cfg)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if txt_class_to_coco_category is None:
        txt_class_to_coco_category = {0: 1, 1: 2}

    if categories is None:
        categories = [
            {"id": 1, "name": "building", "supercategory": "object"},
            {"id": 2, "name": "road", "supercategory": "object"},
        ]

    coco: dict[str, Any] = {
        "info": {
            "description": split_name or "SpaceNet8 instance segmentation export",
            "version": "1.0",
        },
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": categories,
    }

    ann_id = 1

    for idx, sample in enumerate(samples, start=1):
        if "image_path" not in sample:
            raise ValueError(f"Sample without image_path in position {idx}: {sample}")

        image_path = Path(sample["image_path"])
        label_path = sample.get("label_path", None)
        image_id = _safe_int(sample.get("image_id", idx), default=idx)

        # COCO image entry
        coco["images"].append(
            {
                "id": image_id,
                "file_name": image_path.name,
                "width": size,
                "height": size,
            }
        )

        if label_path is None:
            continue

        instances = _parse_yolo_seg_label_file(
            label_path=label_path,
            size=size,
            encoding=encoding,
            remove_duplicate_last_point=bool(getattr(cfg, "remove_duplicate_last_point", True)),
            clamp_coords=bool(getattr(cfg, "clamp_coords", True)),
            min_points_per_instance=int(getattr(cfg, "min_points_per_instance", 3)),
            txt_class_to_coco_category=txt_class_to_coco_category,
            ignore_invalid_polygons=bool(getattr(cfg, "ignore_invalid_polygons", True)),
        )

        for inst in instances:
            seg = inst["segmentation"]
            bbox = _polygon_bbox_xywh(seg)
            area = _polygon_area(seg)

            # Ignore degenerate polygons for robustness.
            if area <= 0.0 or bbox[2] <= 0.0 or bbox[3] <= 0.0:
                continue

            coco["annotations"].append(
                {
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": int(inst["category_id"]),
                    "segmentation": [seg],
                    "bbox": bbox,
                    "area": float(area),
                    "iscrowd": 0,
                }
            )
            ann_id += 1

    out_path.write_text(json.dumps(coco, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path