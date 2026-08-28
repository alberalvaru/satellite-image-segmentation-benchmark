from __future__ import annotations

import json
import time
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor
import torchvision.transforms.functional as TF

from src.utils.paths import get_data_paths
from src.utils.tif_visualizer import tif_to_png_visualizer


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]


def _load_val_manifest(dataset_dir: Path) -> list[dict]:
    """
    Load validation samples from the COCO export used by RF-DETR.
    Expected files:
      - dataset_dir / "valid" / "_annotations.coco.json"
      - dataset_dir / "valid" / <file_name  dataset_dir = Path(dataset_dir)
      """
    ann_path = dataset_dir / "valid" / "_annotations.coco.json"
    if not ann_path.exists():
        raise FileNotFoundError(f"Validation annotation file not found: {ann_path}")

    data = json.loads(ann_path.read_text(encoding="utf-8"))

    images = sorted(data.get("images", []), key=lambda x: int(x["id"]))

    samples = []
    for im in images:
        file_name = im["file_name"]
        samples.append(
            {
                "image_id": int(im["id"]),
                "file_name": file_name,
                "image_path": dataset_dir / "valid" / file_name,
            }
        )

    return samples


def _guess_aoi_from_filename_or_path(image_path: Path) -> str:
    """
    Recover aoi_short from the path when it is not stored in the COCO cache.
    """
    lower = str(image_path).lower()

    candidates = [
        "germany",
        "louisiana_east",
        "louisiana_west",
    ]
    for c in candidates:
        if c in lower:
            return c
    return "unknown"


def _sanitize_polygon(contour: np.ndarray, min_points: int = 3) -> list[tuple[float, float]]:
    if contour.ndim == 3:
        contour = contour[:, 0, :]
    contour = np.asarray(contour, dtype=np.float32)

    if contour.shape[0] < min_points:
        return []

    pts = [(float(p[0]), float(p[1])) for p in contour]

    if len(pts) >= 2:
        if abs(pts[0][0] - pts[-1][0]) < 1e-6 and abs(pts[0][1] - pts[-1][1]) < 1e-6:
            pts = pts[:-1]

    if len(pts) < min_points:
        return []

    return pts


def _mask_to_polygons(mask: np.ndarray, min_area_px: float = 3.0, min_points: int = 3) -> list[list[tuple[float, float]]]:
    mask = (mask > 0).astype(np.uint8)
    if mask.max() == 0:
        return []

    contours, _ = cv2.findContours(mask, mode=cv2.RETR_EXTERNAL, method=cv2.CHAIN_APPROX_SIMPLE)
    polys = []

    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_area_px:
            continue
        poly = _sanitize_polygon(cnt, min_points=min_points)
        if len(poly) >= min_points:
            polys.append(poly)

    return polys


def _detections_to_yolo_seg_txt(
    detections,
    out_txt: Path,
    h: int,
    w: int,
    *,
    min_area_px: float = 3.0,
    class_id_to_txt: dict[int, int] | None = None,
) -> Path:
    """
    Convert supervision.Detections from RF-DETR Seg to YOLO-seg text format.
    """
    out_txt.parent.mkdir(parents=True, exist_ok=True)

    if class_id_to_txt is None:
        class_id_to_txt = {0: 0, 1: 1}

    lines: list[str] = []

    if not hasattr(detections, "class_id") or detections.class_id is None:
        out_txt.write_text("", encoding="utf-8")
        return out_txt

    if not hasattr(detections, "mask") or detections.mask is None:
        out_txt.write_text("", encoding="utf-8")
        return out_txt

    class_ids = np.asarray(detections.class_id)
    masks = np.asarray(detections.mask)

    for cls_id, mask in zip(class_ids, masks):
        cls_id = int(cls_id)
        if cls_id not in class_id_to_txt:
            continue

        txt_class = int(class_id_to_txt[cls_id])
        polys = _mask_to_polygons(mask.astype(np.uint8), min_area_px=min_area_px, min_points=3)

        for poly in polys:
            coords = []
            for x, y in poly:
                x_n = min(max(x / max(1.0, (w - 1)), 0.0), 1.0)
                y_n = min(max(y / max(1.0, (h - 1)), 0.0), 1.0)
                coords.extend([f"{x_n:.6f}", f"{y_n:.6f}"])

            if len(coords) >= 6:
                lines.append(f"{txt_class} " + " ".join(coords))

    out_txt.write_text("\n".join(lines), encoding="utf-8")
    return out_txt


def _get_rfdetr_device(model) -> torch.device:
    if not hasattr(model, "model") or not hasattr(model.model, "device"):
        raise AttributeError(
            "Could not locate model.model.device in the RF-DETR wrapper. "
            "Check the installed rfdetr version and model structure."
        )
    return torch.device(model.model.device)


def _get_rfdetr_resolution(model) -> tuple[int, int]:
    if not hasattr(model, "model") or not hasattr(model.model, "resolution"):
        raise AttributeError(
            "Could not locate model.model.resolution in the RF-DETR wrapper."
        )

    res = model.model.resolution
    if isinstance(res, int):
        return (int(res), int(res))
    if isinstance(res, (tuple, list)) and len(res) == 2:
        return (int(res[0]), int(res[1]))

    raise ValueError(f"Invalid RF-DETR resolution: {res}")


def _prepare_rfdetr_tensor(img_rgb: np.ndarray, model) -> torch.Tensor:
    """
    Preprocess outside the timed region so latency covers only the forward pass.
    This follows the standard predict() path:
    - to_tensor() -> [3,H,W] in [0,1]
    - ImageNet normalization
    - resize to the model resolution
    - add the batch dimension
    """
    device = _get_rfdetr_device(model)
    target_hw = _get_rfdetr_resolution(model)

    x = to_tensor(img_rgb).to(device)  # [3,H,W] float en [0,1]
    x = TF.normalize(x, mean=_IMAGENET_MEAN, std=_IMAGENET_STD)
    x = TF.resize(x, size=list(target_hw), antialias=True)
    x = x.unsqueeze(0)  # [1,3,H,W]
    return x


@torch.no_grad()
def _forward_only_rfdetr(model, x: torch.Tensor):
    """
    Run the internal RF-DETR nn.Module forward pass without postprocessing.
    """
    if not hasattr(model, "model") or not hasattr(model.model, "model"):
        raise AttributeError(
            "Could not locate the internal nn.Module at model.model.model."
        )
    return model.model.model(x)


# -----------------------------------------------------------------------------
# Main inference / QC
# -----------------------------------------------------------------------------

@torch.no_grad()
def run_rfdetr_seg_inference(
    cfg,
    model,
    dataset_dir: Path,
    out_dir: Path,
    n_samples: int = 10,
    score_thr: float | None = None,
) -> None:
    """
    Generate visual QC for RF-DETR Seg on a reproducible validation sample.

    Latencia:
        - Model-only latency (ms/image) includes the internal nn.Module forward
            pass and CUDA synchronization when applicable.
        - It excludes disk I/O, preprocessing, postprocessing, YOLO-seg export,
            overlays, image writing, and file copies.

    Salidas:
      - <j>__<aoi>__<image_id>__img.png
      - <j>__<aoi>__<image_id>__pred.png
    - <j>__<aoi>__<image_id>__gtmaster.png (when available)
    - latency_per_sample.csv
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    score_thr = float(score_thr if score_thr is not None else getattr(cfg, "metric_score_thr", 0.5))

    samples = _load_val_manifest(Path(dataset_dir))
    if len(samples) == 0:
        raise RuntimeError(f"No validation images found in {dataset_dir}")

    # Shuffle indices for reproducible sampling, matching semantic segmentation.
    rng = random.Random(cfg.seed)
    idxs = list(range(len(samples)))
    rng.shuffle(idxs)
    idxs = idxs[: min(n_samples, len(idxs))]

    paths = get_data_paths(getattr(cfg, "data_root", "data"))
    gt_master_dir = paths.interim / "gt_master"

    tmp_root = out_dir / "_tmp_pred_txt"
    tmp_root.mkdir(parents=True, exist_ok=True)

    device = _get_rfdetr_device(model)

    latency_rows: list[dict] = []
    latency_ms_values: list[float] = []

    for j, idx in enumerate(idxs):
        sample = samples[idx]

        image_id = int(sample["image_id"])
        image_path = Path(sample["image_path"])
        aoi = _guess_aoi_from_filename_or_path(image_path)

        if not image_path.exists():
            raise FileNotFoundError(f"Image not found for QC: {image_path}")

        # Read the source image outside the timed region.
        img_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise RuntimeError(f"Could not read image: {image_path}")

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w = img_rgb.shape[:2]

        # Preprocess outside the timed region.
        x = _prepare_rfdetr_tensor(img_rgb, model)

        # Measure model-only latency.
        if device.type == "cuda":
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        _ = _forward_only_rfdetr(model, x)
        if device.type == "cuda":
            torch.cuda.synchronize()

        latency_ms = (time.perf_counter() - t0) * 1000.0
        latency_ms_values.append(latency_ms)

        latency_rows.append(
            {
                "sample_order": j,
                "dataset_idx": int(idx),
                "image_id": image_id,
                "aoi": aoi,
                "image_path": str(image_path),
                "latency_ms": float(latency_ms),
            }
        )

        # Use predict() only for visual QC after timing.
        detections = model.predict(img_rgb, threshold=score_thr)

        # Save the source image.
        img_png = out_dir / f"{j:02d}__{aoi}__{image_id}__img.png"
        Image.fromarray(img_rgb).save(img_png)

        # 2) convertir pred a txt YOLO-seg
        pred_txt = tmp_root / f"{j:02d}__{aoi}__{image_id}__pred.txt"
        _detections_to_yolo_seg_txt(
            detections=detections,
            out_txt=pred_txt,
            h=h,
            w=w,
            min_area_px=3.0,
            class_id_to_txt={0: 0, 1: 1},
        )

        # 3) overlay
        pred_png_base = out_dir / f"{j:02d}__{aoi}__{image_id}__pred.png"
        shutil.copy2(img_png, pred_png_base)

        tif_to_png_visualizer(
            tif_path=pred_png_base,
            yolo_txt=pred_txt,
            out_dir=out_dir,
            delete_plain_if_annotated=True,
        )

        # 4) copiar gt_master si existe
        gt_master_name = f"{aoi}__{image_id}_gt.png"
        src_ctx = gt_master_dir / gt_master_name
        if src_ctx.exists():
            dst_ctx = out_dir / f"{j:02d}__{aoi}__{image_id}__gtmaster.png"
            shutil.copy2(src_ctx, dst_ctx)

    # CSV de latencias
    latency_mean = float(np.mean(latency_ms_values)) if latency_ms_values else float("nan")

    latency_rows.append(
        {
            "sample_order": "MEAN",
            "dataset_idx": "",
            "image_id": "",
            "aoi": "",
            "image_path": "",
            "latency_ms": latency_mean,
        }
    )

    latency_df = pd.DataFrame(latency_rows)
    latency_csv = out_dir / "latency_per_sample.csv"
    latency_df.to_csv(latency_csv, index=False, encoding="utf-8")

    print(f"[OK] RF-DETR Seg QC saved to: {out_dir}")
    print(f"[OK] Latencies saved to: {latency_csv}")
    if latency_ms_values:
        print(f"[OK] Average latency model: {latency_mean:.3f} ms/img over {len(latency_ms_values)} samples")


    # Backward-compatible entry point for existing callers.
    run_rtdetr_seg_inference = run_rfdetr_seg_inference