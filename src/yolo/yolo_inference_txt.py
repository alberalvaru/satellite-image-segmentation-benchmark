# src/yolo/inference_txt.py

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from ultralytics import YOLO


# -----------------------------------------------------------------------------
# Helper functions
# -----------------------------------------------------------------------------

def _move_cfg_device(cfg) -> str:
    """
    Return a valid Ultralytics inference device as a string.

    If the configured device requests CUDA but no CUDA-compatible device
    is available, inference falls back to the CPU.
    """
    if hasattr(cfg, "device"):
        dev = str(cfg.device)

        if dev.startswith("cuda") and not torch.cuda.is_available():
            return "cpu"

        return dev

    return "cuda" if torch.cuda.is_available() else "cpu"


def result_to_yolo_seg_txt(
    result,
    out_txt: Path,
    *,
    conf_thres: float = 0.25,
    min_points: int = 3,
) -> Path:
    """
    Convert an Ultralytics YOLO segmentation result to YOLO segmentation
    text format:

        <class_id> x1 y1 x2 y2 ... xn yn

    Polygon coordinates are normalized to the range ``[0, 1]``. This
    preserves compatibility with the shared project format expected by
    the generic COCO exporter.

    Args:
        result:
            Ultralytics ``Result`` object, typically ``results[0]``.
        out_txt:
            Output path for the generated annotation file.
        conf_thres:
            Minimum confidence score required to retain an instance.
        min_points:
            Minimum number of vertices required for a valid polygon.

    Returns:
        Path to the generated YOLO segmentation annotation file.

    Notes:
        - An empty annotation file is generated when no detections are
          available.
        - Polygon coordinates are obtained from ``result.masks.xy`` in
          absolute image coordinates.
        - Class identifiers are obtained from ``result.boxes.cls``.
        - Coordinates are normalized using ``result.orig_shape``.
    """
    out_txt = Path(out_txt)
    out_txt.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Generate an empty annotation file when no masks are available.
    if (
        result.masks is None
        or result.boxes is None
        or len(result.masks.xy) == 0
    ):
        out_txt.write_text(
            "",
            encoding="utf-8",
        )
        return out_txt

    H, W = result.orig_shape

    classes = (
        result.boxes.cls
        .detach()
        .cpu()
        .numpy()
    )
    confs = (
        result.boxes.conf
        .detach()
        .cpu()
        .numpy()
    )

    # List of polygons expressed in absolute image coordinates.
    polys = result.masks.xy

    lines: list[str] = []

    for cls_id, conf, poly in zip(
        classes,
        confs,
        polys,
    ):
        if float(conf) < conf_thres:
            continue

        poly = np.asarray(
            poly,
            dtype=np.float32,
        )

        # Retain only two-dimensional polygons with the configured
        # minimum number of vertices.
        if poly.ndim != 2 or poly.shape[1] != 2:
            continue

        if poly.shape[0] < min_points:
            continue

        # Normalize coordinates to the range [0, 1].
        x = np.clip(
            poly[:, 0] / float(W),
            0.0,
            1.0,
        )
        y = np.clip(
            poly[:, 1] / float(H),
            0.0,
            1.0,
        )

        coords = []

        for xi, yi in zip(x, y):
            coords.append(
                f"{float(xi):.6f}"
            )
            coords.append(
                f"{float(yi):.6f}"
            )

        if len(coords) >= 2 * min_points:
            lines.append(
                f"{int(cls_id)} "
                + " ".join(coords)
            )

    out_txt.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    return out_txt


# -----------------------------------------------------------------------------
# Main inference function
# -----------------------------------------------------------------------------

@torch.no_grad()
def run_yolo_inference_txt(
    cfg,
    weights_path: Path,
    samples: list[dict[str, Any]],
    out_txt_dir: Path,
):
    """
    Run YOLO instance segmentation inference and save predictions in
    YOLO segmentation text format.

    Expected sample structure:

        {
            "image_path": Path | str,
            "label_path": Path | str | None,
            "image_id": int | None,
        }

    The ``label_path`` and ``image_id`` fields are retained for
    compatibility with the shared project sample structure.

    One output file is generated for each input image:

        out_txt_dir/<image_stem>.txt

    Each output line follows this format:

        <class_id> x1 y1 x2 y2 ... xn yn

    Coordinates are normalized to the range ``[0, 1]``.

    Args:
        cfg:
            YOLO experiment configuration.
        weights_path:
            Path to the YOLO checkpoint.
        samples:
            Sample metadata prepared by the experiment runner.
        out_txt_dir:
            Directory in which prediction files will be stored.

    Returns:
        List of dictionaries containing output paths and Ultralytics
        timing metadata for each sample:

        {
            "image_path": ...,
            "txt_path": ...,
            "preprocess_ms": ...,
            "inference_ms": ...,
            "postprocess_ms": ...,
        }

    Notes:
        Timing metadata is returned even when it is not required by the
        evaluator, allowing the function to also support profiling and
        diagnostic workflows.
    """
    out_txt_dir = Path(out_txt_dir)
    out_txt_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    if len(samples) == 0:
        raise RuntimeError(
            "run_yolo_inference_txt received an empty sample list"
        )

    device = getattr(cfg, "device", "0")

    conf_thres = float(
        getattr(cfg, "conf_thres", 0.25)
    )
    min_points = int(
        getattr(
            cfg,
            "min_points_per_instance",
            3,
        )
    )

    # Load the YOLO model.
    model = YOLO(str(weights_path))

    inference_rows: list[dict[str, Any]] = []

    for sample in samples:
        image_path = Path(sample["image_path"])
        txt_path = (
            out_txt_dir
            / f"{image_path.stem}.txt"
        )

        results = model(
            str(image_path),
            conf=conf_thres,
            verbose=False,
            device=device,
        )
        result = results[0]

        # Convert predictions to the shared project annotation format.
        result_to_yolo_seg_txt(
            result=result,
            out_txt=txt_path,
            conf_thres=conf_thres,
            min_points=min_points,
        )

        speed = getattr(result, "speed", {}) or {}

        inference_rows.append(
            {
                "image_path": image_path,
                "txt_path": txt_path,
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

    return inference_rows