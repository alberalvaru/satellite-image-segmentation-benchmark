from pathlib import Path
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset
from torchvision import tv_tensors
from torchvision.tv_tensors import Image, Mask

from src.semseg.transforms import get_transforms
from src.semseg.rasterize import yolo_txt_to_class_mask

class SemSegDataset(Dataset):
    def __init__(self, df, norm_labels_root: Path, cfg, train: bool):
        self.df = df.reset_index(drop=True)
        self.norm_labels_root = Path(norm_labels_root)
        self.cfg = cfg
        self.tfms = get_transforms(cfg, train=train)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        aoi_short = row["aoi_short"]
        image_id = row["image_id"]

        img_path = Path(row["image_path"])
        txt_path = self.norm_labels_root / aoi_short / f"{image_id}.txt"

        img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)  # if tif -> OpenCV
        if img_bgr is None:
            raise RuntimeError(f"Image not found: {img_path}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        H, W = img_rgb.shape[:2]
        mask_np = yolo_txt_to_class_mask(
            txt_path=txt_path, H=H, W=W,
            txt_to_semseg=self.cfg.txt_to_semseg,
            draw_order=(0, 1),
        )

        img = torch.from_numpy(img_rgb).permute(2, 0, 1).contiguous()  # uint8
        mask_t = torch.from_numpy(mask_np.astype(np.int64))            # long ids

        img = Image(img)
        mask = Mask(mask_t)

        img, mask = self.tfms(img, mask)

        # torchvision v2 may return Mask with original dtype; ensure long
        mask = mask.to(torch.int64)

        return img, mask