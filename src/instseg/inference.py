# src/instseg/inference.py
from __future__ import annotations

from pathlib import Path
import random
import shutil

import cv2
import numpy as np
import torch
import time
import pandas as pd
from torchvision.utils import save_image

from src.instseg.models.factory import build_instseg_model
from src.utils.paths import get_data_paths
from src.utils.tif_visualizer import tif_to_png_visualizer


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def _move_cfg_device(cfg) -> torch.device:
    if hasattr(cfg, "device"):
        if str(cfg.device).startswith("cuda") and not torch.cuda.is_available():
            return torch.device("cpu")
        return torch.device(cfg.device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _dataset_meta(ds, idx: int) -> dict:
    """
    Recover minimal metadata from the dataset DataFrame.
    Expected columns: aoi_short, image_id, image_path, txt_path.
    """
    if not hasattr(ds, "df"):
        raise AttributeError("The dataset does not expose df; QC metadata is unavailable.")

    row = ds.df.iloc[idx]
    return {
        "aoi_short": row["aoi_short"],
        "image_id": row["image_id"],
        "image_path": Path(row["image_path"]),
        "txt_path": Path(row["txt_path"]),
    }


def _tensor_to_png(img: torch.Tensor, out_path: Path) -> Path:
    """
    Save a dataset input image as a PNG for visualization.

    Instance segmentation does not apply external normalization; only resize
    and ToDtype(scale=True), so img is already approximately in [0, 1].
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    x = img.detach().cpu().clone()
    x = x.clamp(0.0, 1.0)
    save_image(x, str(out_path))
    return out_path


def _sanitize_polygon(contour: np.ndarray, min_points: int = 3) -> list[tuple[float, float]]:
    """
    Normalize a contour from cv2.findContours with shape [N,1,2] or [N,2].
    Return a list of (x, y) points.
    """
    if contour.ndim == 3:
        contour = contour[:, 0, :]
    contour = np.asarray(contour, dtype=np.float32)

    if contour.shape[0] < min_points:
        return []

    pts = [(float(p[0]), float(p[1])) for p in contour]

    # eliminar duplicado final si existe
    if len(pts) >= 2:
        if abs(pts[0][0] - pts[-1][0]) < 1e-6 and abs(pts[0][1] - pts[-1][1]) < 1e-6:
            pts = pts[:-1]

    if len(pts) < min_points:
        return []

    return pts


def _mask_to_polygons(mask: np.ndarray, min_area_px: float = 3.0, min_points: int = 3) -> list[list[tuple[float, float]]]:
    """
    Convert a binary [H,W] mask into external contour polygons.

    External contours are sufficient for QC. Return one polygon per disconnected
    component.
    """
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


def _predictions_to_yolo_seg_txt(
    output: dict[str, torch.Tensor],
    out_txt: Path,
    h: int,
    w: int,
    score_thr: float = 0.5,
    mask_thr: float = 0.5,
    min_area_px: float = 3.0,
) -> Path:
    """
    Convert Mask R-CNN output to YOLO-seg text for tif_to_png_visualizer.

    Mapeo de clases:
      model label 1 -> txt class 0 (building)
      model label 2 -> txt class 1 (road)
    """
    out_txt.parent.mkdir(parents=True, exist_ok=True)

    labels = output["labels"].detach().cpu().to(torch.int64)
    scores = output["scores"].detach().cpu()
    masks = output["masks"].detach().cpu()  # [N,1,H,W]

    if masks.ndim == 4 and masks.shape[1] == 1:
        masks = masks[:, 0]

    lines: list[str] = []

    for i in range(len(labels)):
        score = float(scores[i].item())
        if score < score_thr:
            continue

        label_model = int(labels[i].item())
        if label_model not in (1, 2):
            # Ignore background and unexpected classes.
            continue

        txt_class = label_model - 1

        mask_bin = (masks[i].numpy() >= mask_thr).astype(np.uint8)
        polys = _mask_to_polygons(mask_bin, min_area_px=min_area_px, min_points=3)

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


# -----------------------------------------------------------------------------
# Main inference / QC
# -----------------------------------------------------------------------------

@torch.no_grad()
def run_instseg_inference(
    cfg,
    weights_path: Path,
    ds,
    out_dir: Path,
    n_samples: int = 10,
    score_thr: float | None = None,
    mask_thr: float | None = None,
) -> None:
    """
    Generate visual QC for validation samples and record model-only latency
    (ms/image) in a CSV.

    Model-only latency includes the forward pass and CUDA synchronization when
    applicable. It excludes disk reads, sample selection, PNG writes, and copies.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = _move_cfg_device(cfg)

    # construir modelo y cargar pesos
    model = build_instseg_model(cfg).to(device).eval()
    ckpt = torch.load(weights_path, map_location="cpu")
    model.load_state_dict(ckpt["model"], strict=True)

    score_thr = float(score_thr if score_thr is not None else getattr(cfg, "metric_score_thr", 0.5))
    mask_thr = float(mask_thr if mask_thr is not None else getattr(cfg, "metric_mask_thr", 0.5))

    # Select reproducible sample indices.
    rng = random.Random(cfg.seed)
    idxs = list(range(len(ds)))
    rng.shuffle(idxs)
    idxs = idxs[: min(n_samples, len(ds))]

    paths = get_data_paths(getattr(cfg, "data_root", "data"))
    gt_master_dir = paths.interim / "gt_master"

    tmp_root = out_dir / "_tmp_pred_txt"
    tmp_root.mkdir(parents=True, exist_ok=True)

    latency_rows: list[dict] = []
    latency_ms_values: list[float] = []

    for j, idx in enumerate(idxs):
        img, _target = ds[idx]   # image already trasnsformed/resized 
        meta = _dataset_meta(ds, idx)
        aoi = meta["aoi_short"]
        image_id = meta["image_id"]

        x = [img.to(device)]

        # ------------------------------
        # Latencia pura del modelo
        # ------------------------------
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        outputs = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        latency_ms_values.append(latency_ms)

        out = outputs[0]

        latency_rows.append(
            {
                "sample_order": j,
                "dataset_idx": int(idx),
                "aoi": aoi,
                "image_id": image_id,
                "latency_ms": float(latency_ms),
            }
        )

        # 1) save transformed input image as PNG for visual comparison
        img_png = out_dir / f"{j:02d}__{aoi}__{image_id}__img.png"
        _tensor_to_png(img, img_png)

        # 2) convert predictions to YOLO-seg text and save
        h, w = int(img.shape[-2]), int(img.shape[-1])
        pred_txt = tmp_root / f"{j:02d}__{aoi}__{image_id}__pred.txt"
        _predictions_to_yolo_seg_txt(
            output=out,
            out_txt=pred_txt,
            h=h,
            w=w,
            score_thr=score_thr,
            mask_thr=mask_thr,
            min_area_px=3.0,
        )

        # Create a base PNG and render the prediction overlay.
        pred_png_base = out_dir / f"{j:02d}__{aoi}__{image_id}__pred.png"
        shutil.copy2(img_png, pred_png_base)

        tif_to_png_visualizer(
            tif_path=pred_png_base,
            yolo_txt=pred_txt,
            out_dir=out_dir,
            delete_plain_if_annotated=True,
        )

        
        gt_master_name = f"{aoi}__{image_id}_gt.png"
        src_ctx = gt_master_dir / gt_master_name
        if src_ctx.exists():
            dst_ctx = out_dir / f"{j:02d}__{aoi}__{image_id}__gtmaster.png"
            shutil.copy2(src_ctx, dst_ctx)

    # ------------------------------
    # CSV of latencies per sample + mean
    # ------------------------------
    latency_mean = float(np.mean(latency_ms_values)) if latency_ms_values else float("nan")

    latency_rows.append(
        {
            "sample_order": "MEAN",
            "dataset_idx": "",
            "aoi": "",
            "image_id": "",
            "latency_ms": latency_mean,
        }
    )

    latency_df = pd.DataFrame(latency_rows)
    latency_csv = out_dir / "latency_per_sample.csv"
    latency_df.to_csv(latency_csv, index=False, encoding="utf-8")

    print(f"[OK] QC instseg saved in: {out_dir}")
    print(f"[OK] Latencies saved in: {latency_csv}")
    if latency_ms_values:
        print(f"[OK] Model average latency: {latency_mean:.3f} ms/img over {len(latency_ms_values)} samples")
