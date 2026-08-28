# src/semseg/inference.py
from __future__ import annotations

import time
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torchvision.utils import save_image

from src.semseg.models.factory import build_semseg_model
from src.utils.paths import get_data_paths


def _denormalize(img: torch.Tensor, cfg) -> torch.Tensor:
    """
    img: [3,H,W] float tensor, possibly normalized.
    Return a float tensor in [0, 1] for saving or visualization.
    """
    x = img.detach().cpu().clone()

    if cfg.normalize == "imagenet":
        mean = torch.tensor(cfg.imagenet_mean, dtype=x.dtype).view(3, 1, 1)
        std = torch.tensor(cfg.imagenet_std, dtype=x.dtype).view(3, 1, 1)
        x = x * std + mean

    elif cfg.normalize == "custom":
        if cfg.custom_mean is None or cfg.custom_std is None:
            raise ValueError("normalize='custom' requires cfg.custom_mean and cfg.custom_std")
        mean = torch.tensor(cfg.custom_mean, dtype=x.dtype).view(3, 1, 1)
        std = torch.tensor(cfg.custom_std, dtype=x.dtype).view(3, 1, 1)
        x = x * std + mean

    elif cfg.normalize is None:
        # Without Normalize, the tensor is already approximately in [0, 1].
        pass

    else:
        raise ValueError(f"Invalid normalize value in _denormalize: {cfg.normalize}")

    x = x.clamp(0.0, 1.0)
    return x


def _colorize_mask(mask: np.ndarray, cfg) -> np.ndarray:
    """
    mask: [H,W] class IDs.
    Return an RGB uint8 image.
    """
    # simple static palette (bg, building, road)
    palette = {
        0: (0, 0, 0),
        1: (255, 0, 0),     # building rojo
        2: (0, 255, 255),   # road cyan
    }
    h, w = mask.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for k, color in palette.items():
        out[mask == k] = color
    return out


@torch.no_grad()
def run_semseg_inference(
    cfg,
    weights_path: Path,
    ds,                       # val_ds (SemSegCachedDataset)
    out_dir: Path,
    n_samples: int = 15,
) -> None:
    """
    Run semantic inference on a reproducible validation sample, save visualizations,
    and record model-only latency (ms/image) in a CSV.

    Model-only latency includes the forward pass and CUDA synchronization when
    applicable. It excludes disk reads, sample selection, PNG writes, and copies.

    Outputs in  out_dir:
      - <j>__<aoi>__<image_id>__img.png
      - <j>__<aoi>__<image_id>__gt.png
      - <j>__<aoi>__<image_id>__pred.png
      - <j>__<aoi>__<image_id>__gtmaster.png (si existe)
      - latency_per_sample.csv  ( a column for each sample + a row with the mean latency)
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    # build model and load weights
    model = build_semseg_model(cfg).to(device).eval()
    ckpt = torch.load(weights_path, map_location="cpu")
    model.load_state_dict(ckpt["model"], strict=True)

    # Select reproducible sample indices.
    rng = random.Random(cfg.seed)
    idxs = list(range(len(ds)))
    rng.shuffle(idxs)
    idxs = idxs[: min(n_samples, len(idxs))]

    paths = get_data_paths(getattr(cfg, "data_root", "data"))
    gt_master_dir = paths.interim / "gt_master"

    latency_rows: list[dict] = []
    latency_ms_values: list[float] = []

    for j, idx in enumerate(idxs):
        img, mask = ds[idx]  # already transformed/cropped/loaded -> out of the pure latency timing
        meta = ds.get_meta(idx)
        aoi = meta["aoi_short"]
        image_id = meta["image_id"]

        x = img.unsqueeze(0).to(device)

        # ------------------------------
        # Pure model latency timing (forward + sync)
        # ------------------------------
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        logits = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        latency_ms_values.append(latency_ms)

        pred = torch.argmax(logits, dim=1).squeeze(0).detach().cpu().numpy().astype(np.uint8)
        gt = mask.detach().cpu().numpy().astype(np.uint8)

        latency_rows.append(
            {
                "sample_order": j,
                "dataset_idx": int(idx),
                "aoi": aoi,
                "image_id": image_id,
                "latency_ms": float(latency_ms),
            }
        )

        # save input image (denormalized)
        img_out = _denormalize(img, cfg)
        img_path = out_dir / f"{j:02d}__{aoi}__{image_id}__img.png"
        save_image(img_out, str(img_path))

        # Save colorized masks.
        gt_rgb = _colorize_mask(gt, cfg)
        pred_rgb = _colorize_mask(pred, cfg)

        gt_path = out_dir / f"{j:02d}__{aoi}__{image_id}__gt.png"
        pred_path = out_dir / f"{j:02d}__{aoi}__{image_id}__pred.png"

        cv2.imwrite(str(gt_path), cv2.cvtColor(gt_rgb, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(pred_path), cv2.cvtColor(pred_rgb, cv2.COLOR_RGB2BGR))

        # copy gt_master context if exists
        gt_master_name = f"{aoi}__{image_id}_gt.png"
        src_ctx = gt_master_dir / gt_master_name
        if src_ctx.exists():
            dst_ctx = out_dir / f"{j:02d}__{aoi}__{image_id}__gtmaster.png"
            shutil.copy2(src_ctx, dst_ctx)

    # ------------------------------
    # CSV with latencies per sample + mean
    # ------------------------------
    if latency_ms_values:
        latency_mean = float(np.mean(latency_ms_values))
    else:
        latency_mean = float("nan")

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

    print(f"[OK] Inference semseg saved in: {out_dir}")
    print(f"[OK] Latencies saved in: {latency_csv}")
    if latency_ms_values:
        print(f"[OK] Average model latency: {latency_mean:.3f} ms/img over {len(latency_ms_values)} samples")