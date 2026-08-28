from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def _polygon_bbox_xywh(seg: list[float]) -> list[float]:
    xs = seg[0::2]
    ys = seg[1::2]
    x0 = min(xs)
    y0 = min(ys)
    x1 = max(xs)
    y1 = max(ys)
    return [float(x0), float(y0), float(x1 - x0), float(y1 - y0)]


def export_yolo_predictions_to_coco_results(
    pred_instances: list[dict[str, Any]],
    out_path: str | Path,
) -> Path:
    """
    Exports prediction results to COCO results format:
    a list of objects, not a complete COCO dictionary.

    Each instance should come as:
        {
            "image_id": int,
            "category_id": int,
            "segmentation": [x1, y1, x2, y2, ...],   # optional
            "bbox": [x, y, w, h],                    # optional
            "score": float,
        }
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results = []

    for inst in pred_instances:
        row = {
            "image_id": int(inst["image_id"]),
            "category_id": int(inst["category_id"]),
            "score": float(inst["score"]),
            "bbox": [float(v) for v in inst["bbox"]],
        }

        if "segmentation" in inst and inst["segmentation"] is not None:
            row["segmentation"] = [inst["segmentation"]]

        results.append(row)

    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path
