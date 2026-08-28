# src/semseg/dataset_cached.py
from __future__ import annotations

import os
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import tv_tensors
from torchvision.tv_tensors import Image, Mask

from src.semseg.transforms import get_transforms


class SemSegCachedDataset(Dataset):
    """
    Dataset semseg reads:
      - image: row['image_path'] (tif)
      - mask: masks_dir/<aoi>__<image_id>.png  (ids 0..C-1)
    and applies transforms v2 on-the-fly.
    """
    def __init__(self, df, masks_dir: Path, cfg, train: bool):
        self.df = df.reset_index(drop=True)
        self.masks_dir = Path(masks_dir)
        self.cfg = cfg
        self.tfms = get_transforms(cfg, train=train)

    def __len__(self):
        return len(self.df)

    def get_meta(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        return {"aoi_short": row["aoi_short"], "image_id": row["image_id"]}

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        aoi = str(row["aoi_short"])
        image_id = str(row["image_id"])

        img_path = Path(row["image_path"])
        mask_path = self.masks_dir / f"{aoi}__{image_id}.png"

        img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise RuntimeError(f"Image not found: {img_path}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        mask_np = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask_np is None:
            raise RuntimeError(f"Mask not found: {mask_path}")

        img = torch.from_numpy(img_rgb).permute(2, 0, 1).contiguous()  # uint8
        mask_t = torch.from_numpy(mask_np.astype(np.int64))            # long ids

        img = Image(img)
        mask = Mask(mask_t)

        img, mask = self.tfms(img, mask)
        mask = mask.to(torch.int64)

        return img, mask
