# src/instseg/dataset.py

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image as PILImage
from PIL import ImageDraw
from torch.utils.data import Dataset
from torchvision import tv_tensors
from torchvision.tv_tensors import BoundingBoxes, Image, Mask

from src.instseg.transforms import get_transforms


class MaskRCNNInstSegDataset(Dataset):
    """
    Dataset implementation for Mask R-CNN models in torchvision.

    Expects a DataFrame containing at least the following columns:
    - aoi_short
    - image_id
    - image_path
    - txt_path

    Expected annotation format (.txt, one instance per line):

        <class_id> x1 y1 x2 y2 ... xn yn

    Class labels in the annotation files:

        0 -> building
        1 -> road

    Label mapping used by the model:

        1 -> building
        2 -> road
        0 -> background (reserved)
    """

    def __init__(self, df, cfg, train: bool):
        self.df = df.reset_index(drop=True)
        self.cfg = cfg
        self.train = train
        self.tfms = get_transforms(cfg, train=train)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        img_path = Path(row["image_path"])
        txt_path = Path(row["txt_path"])

        # -------------------------
        # 1) Load image
        # -------------------------
        img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)

        if img_bgr is None:
            raise RuntimeError(f"Failed to read image: {img_path}")

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w = img_rgb.shape[:2]

        # Convert uint8 image from [H, W, C] to [C, H, W].
        img_t = torch.from_numpy(img_rgb).permute(2, 0, 1).contiguous()

        img = Image(img_t)  # torchvision tv_tensor image

        # -------------------------
        # 2) Parse instance annotations
        # -------------------------
        boxes_list = []
        labels_list = []
        masks_list = []
        areas_list = []

        if txt_path.exists():
            with open(txt_path, "r", encoding=self.cfg.encoding) as f:
                lines = [line.strip() for line in f if line.strip()]
        else:
            lines = []

        for line in lines:
            parsed = self._parse_txt_line(line=line, w=w, h=h)

            if parsed is None:
                continue

            class_id_txt, polygon_xy, bbox_xyxy, area = parsed

            # Remap annotation labels to the label space expected
            # by Mask R-CNN.
            #
            # Annotation file:
            #   0 = building
            #   1 = road
            #
            # Model:
            #   1 = building
            #   2 = road
            label_model = class_id_txt + 1

            boxes_list.append(bbox_xyxy)
            labels_list.append(label_model)
            areas_list.append(area)

            mask = self._polygon_to_mask(
                polygon=polygon_xy,
                height=h,
                width=w,
            )

            masks_list.append(mask)

        # -------------------------
        # 3) Build target dictionary
        # -------------------------
        if len(boxes_list) == 0:
            boxes_tensor = torch.zeros((0, 4), dtype=torch.float32)
            labels_tensor = torch.zeros((0,), dtype=torch.int64)
            masks_tensor = torch.zeros((0, h, w), dtype=torch.uint8)
            areas_tensor = torch.zeros((0,), dtype=torch.float32)
        else:
            boxes_tensor = torch.tensor(boxes_list, dtype=torch.float32)
            labels_tensor = torch.tensor(labels_list, dtype=torch.int64)
            masks_tensor = torch.stack(masks_list, dim=0).to(torch.uint8)
            areas_tensor = torch.tensor(areas_list, dtype=torch.float32)

        boxes = BoundingBoxes(
            boxes_tensor,
            format="XYXY",
            canvas_size=(h, w),
        )

        masks = Mask(masks_tensor)

        target = {
            "boxes": boxes,
            "labels": labels_tensor,
            "masks": masks,
            "image_id": torch.tensor([idx], dtype=torch.int64),
            "area": areas_tensor,
            "iscrowd": torch.zeros((len(labels_tensor),), dtype=torch.uint8),
        }

        # -------------------------
        # 4) Apply data transformations
        # -------------------------
        img, target = self.tfms(img, target)

        # Enforce expected output dtypes.
        target["labels"] = target["labels"].to(torch.int64)
        target["area"] = target["area"].to(torch.float32)
        target["iscrowd"] = target["iscrowd"].to(torch.uint8)

        # Store masks as uint8 for downstream torchvision operations.
        if "masks" in target:
            target["masks"] = target["masks"].to(torch.uint8)

        return img, target

    def _parse_txt_line(self, line: str, w: int, h: int):
        """
        Parse a single annotation line with the format:

            class_id x1 y1 x2 y2 ... xn yn

        Returns:
            tuple:
                (class_id_txt, polygon_xy, bbox_xyxy, area)

        Returns ``None`` when the input annotation is invalid.
        """
        parts = line.split()

        # Require a class identifier and at least the minimum
        # number of polygon vertices.
        if len(parts) < 1 + 2 * self.cfg.min_points_per_instance:
            return None

        try:
            class_id_txt = int(parts[0])
            coords = list(map(float, parts[1:]))
        except ValueError:
            return None

        if class_id_txt not in (0, 1):
            return None

        if len(coords) % 2 != 0:
            return None

        polygon_xy = []

        for i in range(0, len(coords), 2):
            x_norm = coords[i]
            y_norm = coords[i + 1]

            x = x_norm * (w - 1)
            y = y_norm * (h - 1)

            if self.cfg.clamp_coords:
                x = min(max(x, 0.0), w - 1.0)
                y = min(max(y, 0.0), h - 1.0)

            polygon_xy.append((x, y))

        # Remove a duplicated closing vertex when present.
        if self.cfg.remove_duplicate_last_point and len(polygon_xy) >= 2:
            x0, y0 = polygon_xy[0]
            xN, yN = polygon_xy[-1]

            if abs(x0 - xN) < 1e-6 and abs(y0 - yN) < 1e-6:
                polygon_xy = polygon_xy[:-1]

        if len(polygon_xy) < self.cfg.min_points_per_instance:
            return None

        area = self._polygon_area(polygon_xy)

        if area <= 0:
            if self.cfg.ignore_invalid_polygons:
                return None

        xs = [p[0] for p in polygon_xy]
        ys = [p[1] for p in polygon_xy]

        bbox_xyxy = [min(xs), min(ys), max(xs), max(ys)]

        # Reject degenerate bounding boxes.
        if bbox_xyxy[2] <= bbox_xyxy[0] or bbox_xyxy[3] <= bbox_xyxy[1]:
            if self.cfg.ignore_invalid_polygons:
                return None

        return class_id_txt, polygon_xy, bbox_xyxy, area     
    @staticmethod
    def _polygon_area(polygon_xy):
        """
        Compute polygon area using the shoelace formula.
        """
        if len(polygon_xy) < 3:
            return 0.0

        area = 0.0
        n = len(polygon_xy)

        for i in range(n):
            x1, y1 = polygon_xy[i]
            x2, y2 = polygon_xy[(i + 1) % n]

            area += x1 * y2 - x2 * y1

        return abs(area) * 0.5

    @staticmethod
    def _polygon_to_mask(
        polygon,
        height: int,
        width: int,
    ) -> torch.Tensor:
        """
        Rasterize a polygon into a binary mask of shape [H, W].
        """
        img = PILImage.new("L", (width, height), 0)

        draw = ImageDraw.Draw(img)
        draw.polygon(polygon, outline=1, fill=1)

        mask = np.array(img, dtype=np.uint8)

        return torch.from_numpy(mask)