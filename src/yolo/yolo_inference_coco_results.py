from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO


# -----------------------------------------------------------------------------
# Helper functions
# -----------------------------------------------------------------------------

def _move_cfg_device_for_yolo(cfg) -> str:
    """
    Return a valid device specification for Ultralytics.

    Important considerations:

    - Do not subsequently call ``model.to("0")``, because PyTorch does
      not accept ``"0"`` as a valid device string.
    - Ultralytics accepts values such as ``device=0`` or ``device="0"``
      during inference. This function instead normalizes device identifiers
      to a representation that is also compatible with PyTorch.
    """
    if hasattr(cfg, "device"):
        dev = str(cfg.device).strip().lower()

        if dev == "cpu":
            return "cpu"

        if dev == "cuda":
            return "cuda:0" if torch.cuda.is_available() else "cpu"

        if dev.isdigit():
            return f"cuda:{dev}" if torch.cuda.is_available() else "cpu"

        if dev.startswith("cuda:"):
            return dev if torch.cuda.is_available() else "cpu"

        return dev

    return "cuda:0" if torch.cuda.is_available() else "cpu"


def _get_yolo_pred_to_coco_category_map(
    cfg,
) -> dict[int, int]:
    """
    Return the mapping from contiguous YOLO class identifiers to
    COCO category identifiers.

    Default mapping:

    - YOLO class 0 -> COCO category 1 (building)
    - YOLO class 1 -> COCO category 2 (road)

    A custom mapping can be provided through the experiment configuration:

        cfg.pred_class_to_coco_category = {0: 1, 1: 2}
    """
    return dict(
        getattr(
            cfg,
            "pred_class_to_coco_category",
            {0: 1, 1: 2},
        )
    )


def _xyxy_to_xywh(box_xyxy: np.ndarray) -> list[float]:
    """
    Convert a bounding box from ``[x1, y1, x2, y2]`` to
    ``[x, y, width, height]`` using absolute image coordinates.
    """
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    return [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)]


def _flatten_polygon(
    poly_xy: np.ndarray,
) -> list[float]:
    """
    Convert a polygon array of shape ``[N, 2]`tened
    COCO polygon representation:

        [x1, y1, x2, y2, ...]
    """
    poly_xy = np.asarray(
        poly_xy,
        dtype=np.float32,
    )

    return [
        float(v)
        for v in poly_xy.reshape(-1).tolist()
    ]


def _polygon_bbox_xywh(
    seg: list[float],
) -> list[float]:
    """
    Compute an XYWH bounding box from a flattened polygon segmentation:

        [x1 ...]
    """
    xs = seg[0::2]
    ys = seg[1::2]

    x0 = min(xs)
    y0 = min(ys)
    x1 = max(xs)
    y1 = max(ys)

    return [
        float(x0),
        float(y0),
        float(x1 - x0),
        float(y1 - y0),
    ]


# -----------------------------------------------------------------------------
# Main inference function
# -----------------------------------------------------------------------------

@torch.no_grad()
def run_yolo_inference_coco_results(
    cfg,
    weights_path: Path,
    samples: list[dict[str, Any]],
    out_json: Path,
    *,
    latency_csv: Path | None = None,
    conf_thres: float | None = None,
    min_points: int | None = None,
    include_segmentation: bool = True,
) -> tuple[Path, list[dict[str, Any]], pd.DataFrame]:
    """
    Run YOLO instance segmentation inference and export predictions
    in COCO Results format.

    Expected output format for ``pycocotools.loadRes()``:

        [
            {
                "image_id": int,
                "category_id": int,
                "bbox": [x, y, width, height],
                "score": float,
                "segmentation": [
                    [x1, y1, x2, y2, ...]
                ]
            },
            ...
        ]

    Args:
        cfg:
            Experiment configuration.
        weights_path:
            Path to the YOLO checkpoint.
        samples:
            Sample metadata prepared by the experiment runner. Each
            dictionary must follow this structure:

            {
                "image_path": Path | str,
                "label_path": Path | str | None,
                "image_id": int,
            }

        out_json:
            Output path for the COCO Results JSON file.
        latency_csv:
            Optional output path for the per-image and mean latency CSV.
        conf_thres:
            Confidence threshold used during inference. When omitted,
            ``cfg.conf_thres`` is used.
        min_points:
            Minimum number of polygon vertices required for a valid
            segmentation. When omitted,
            ``cfg.min_points_per_instance`` is used.
        include_segmentation:
            Whether to include polygon segmentations in the exported results.

            When ``False``, only bounding boxes and confidence scores are
            exported, which is suitable for bounding-box-only evaluation.

    Returns:
        Tuple containing:

        - Path to the generated COCO Results JSON file.
        - List of exported prediction dictionaries.
        - DataFrame containing per-image and mean latency measurements.
    """
    out_json = Path(out_json)
    out_json.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if len(samples) == 0:
        raise RuntimeError(
            "run_yolo_inference_coco_results received an empty sample list"
        )

    device = _move_cfg_device_for_yolo(cfg)

    conf_thres = float(
        conf_thres
        if conf_thres is not None
        else getattr(cfg, "conf_thres", 0.25)
    )

    min_points = int(
        min_points
        if min_points is not None
        else getattr(
            cfg,
            "min_points_per_instance",
            3,
        )
    )

    cls_to_coco = _get_yolo_pred_to_coco_category_map(cfg)

    model = YOLO(str(weights_path))

    pred_instances: list[dict[str, Any]] = []
    latency_rows: list[dict[str, Any]] = []

    for sample in samples:
        image_path = Path(sample["image_path"])
        image_id = int(sample["image_id"])

        results = model(
            str(image_path),
            conf=conf_thres,
            verbose=False,
            device=device,
        )
        result = results[0]

        # -----------------------------
        # Per-image latency measurements
        # -----------------------------
        speed = getattr(result, "speed", {}) or {}

        latency_rows.append(
            {
                "image_id": image_id,
                "image_stem": image_path.stem,
                "preprocess_ms": float(
                    speed.get(
                        "preprocess",
                        float("nan"),
                    )
                ),
                "inference_ms": float(
                    speed.get(
                        "inference",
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

        # Skip result processing when no detections are available.
        if result.boxes is None or len(result.boxes) == 0:
            continue

        classes = (
            result.boxes.cls
            .detach()
            .cpu()
            .numpy()
        )
        scores = (
            result.boxes.conf
            .detach()
            .cpu()
            .numpy()
        )
        boxes_xyxy = (
            result.boxes.xyxy
            .detach()
            .cpu()
            .numpy()
        )

        # Retrieve predicted polygons when segmentation export is enabled.
        polys = None

        if (
            include_segmentation
            and result.masks is not None
            and len(result.masks.xy) > 0
        ):
            polys = result.masks.xy

        for i, (
            cls_id,
            score,
            box_xyxy,
        ) in enumerate(
            zip(
                classes,
                scores,
                boxes_xyxy,
            )
        ):
            cls_id = int(cls_id)
            score = float(score)

            if score < conf_thres:
                continue

            if cls_id not in cls_to_coco:
                # Ignore class identifiers that are not included in the
                # configured YOLO-to-COCO mapping.
                continue

            coco_cat = int(
                cls_to_coco[cls_id]
            )

            # Convert the absolute bounding box to XYWH format.
            bbox = _xyxy_to_xywh(box_xyxy)

            row = {
                "image_id": image_id,
                "category_id": coco_cat,
                "bbox": [float(v) for v in bbox],
                "score": score,
            }

            if (
                include_segmentation
                and polys is not None
                and i < len(polys)
            ):
                poly = np.asarray(
                    polys[i],
                    dtype=np.float32,
                )

                # Retain only valid two-dimensional polygons containing
                # at least the configured minimum number of vertices.
                if (
                    poly.ndim == 2
                    and poly.shape[1] == 2
                    and poly.shape[0] >= min_points
                ):
                    seg = _flatten_polygon(poly)

                    # COCO polygon segmentations must be represented as
                    # a list of flattened polygons.
                    row["segmentation"] = [seg]

                    # The bounding box can optionally be recomputed from
                    # the polygon when tighter geometric consistency is
                    # required.
                    #
                    # row["bbox"] = _polygon_bbox_xywh(seg)

            pred_instances.append(row)

    # -------------------------------------------------------------------------
    # Save predictions in COCO Results format
    # -------------------------------------------------------------------------
    # The JSON root must be a list of prediction dictionaries rather than
    # a complete COCO dataset structure.
    out_json.write_text(
        json.dumps(
            pred_instances,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # A project-specific COCO Results export helper may be used instead:
    #
    #     export_coco_results(pred_instances, out_json)

    # -------------------------------------------------------------------------
    # Export latency measurements
    # -------------------------------------------------------------------------
    latency_rows.append(
        {
            "image_id": "MEAN",
            "image_stem": "",
            "preprocess_ms": (
                float(
                    np.nanmean(
                        [
                            r["preprocess_ms"]
                            for r in latency_rows
                        ]
                    )
                )
                if latency_rows
                else float("nan")
            ),
            "inference_ms": (
                float(
                    np.nanmean(
                        [
                            r["inference_ms"]
                            for r in latency_rows
                        ]
                    )
                )
                if latency_rows
                else float("nan")
            ),
            "postprocess_ms": (
                float(
                    np.nanmean(
                        [
                            r["postprocess_ms"]
                            for r in latency_rows
                        ]
                    )
                )
                if latency_rows
                else float("nan")
            ),
        }
    )

    latency_df = pd.DataFrame(latency_rows)

    if latency_csv is not None:
        latency_csv = Path(latency_csv)
        latency_csv.parent.mkdir(
            parents=True,
            exist_ok=True,
        )
        latency_df.to_csv(
            latency_csv,
            index=False,
            encoding="utf-8",
        )

    return out_json, pred_instances, latency_df