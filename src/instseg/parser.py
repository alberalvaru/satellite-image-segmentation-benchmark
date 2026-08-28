# src/instseg/parser.py

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from PIL import Image

from src.config.instseg import InstSegConfig
from src.instseg.schemas import ImageAnnotation, InstanceAnnotation


class InstSegTXTParser:
    """
    Parse annotation files into the canonical ``ImageAnnotation``
    representation.

    Expected format (one instance per line):

        <class_id> x1 y1 x2 y2 ... xn yn

    Where:

    - ``class_id`` is an integer class identifier.
    - Coordinates are normalized to the range [0, 1].
    - Each line represents a single instance.
    """

    def __init__(self, cfg: InstSegConfig):
        self.cfg = cfg

    def parse_dataset(self) -> List[ImageAnnotation]:
        samples: List[ImageAnnotation] = []

        image_paths = sorted(
            self.cfg.dataset.image_dir.glob(f"*{self.cfg.dataset.image_suffix}")
            )
        

        if self.cfg.debug:
            print(
                f"[parser] Images discovered: {len(image_paths)}"
            )

        for image_path in image_paths:
            label_path = (
                self.cfg.dataset.label_dir
                / f"{image_path.stem}{self.cfg.parser.annotation_ext}"
            )

            image_ann = self.parse_one(
                image_path=image_path,
                label_path=label_path,
            )

            if image_ann.is_empty and self.cfg.parser.ignore_empty:
                continue

            samples.append(image_ann)

        return samples

    def parse_one(
        self,
        image_path: Path,
        label_path: Path,
    ) -> ImageAnnotation:
        width, height = self._read_image_size(image_path)

        image_ann = ImageAnnotation(
            image_id=image_path.stem,
            image_path=image_path,
            width=width,
            height=height,
            instances=[],
        )

        if not label_path.exists():
            return image_ann

        with open(
            label_path,
            "r",
            encoding=self.cfg.parser.encoding,
        ) as f:
            lines = [
                line.strip()
                for line in f
                if line.strip()
            ]

        for idx, line in enumerate(lines):
            inst = self._parse_line(
                line=line,
                width=width,
                height=height,
                default_instance_id=f"{image_path.stem}_{idx}",
            )

            if inst is not None:
                image_ann.instances.append(inst)

        return image_ann

    def _parse_line(
        self,
        line: str,
        width: int,
        height: int,
        default_instance_id: str,
    ) -> Optional[InstanceAnnotation]:
        """
        Parse a single annotation line.

        Example:

            0 0.463325 0.861355 0.448590 0.855354 ...

        Returns:
            An ``InstanceAnnotation`` object, or ``None`` if the
             """
        parts = line.split()

        if len(parts) < 1 + 2 * self.cfg.parser.min_points_per_instance:
            return None

        try:
            class_id = int(parts[0])
            coords = list(map(float, parts[1:]))
        except ValueError:
            return None

        if len(coords) % 2 != 0:
            return None

        # Construct polygon vertices.
        polygon = []

        for i in range(0, len(coords), 2):
            x, y = coords[i], coords[i + 1]

            # Convert normalized coordinates to pixel coordinates.
            if self.cfg.parser.coords_normalized:
                x = x * (width - 1)
                y = y * (height - 1)

            if self.cfg.parser.clamp_coords:
                x = min(max(x, 0.0), width - 1.0)
                y = min(max(y, 0.0), height - 1.0)

            polygon.append((x, y))

        # Remove the closing vertex when it duplicates the first one.
        if (
            self.cfg.parser.remove_duplicate_last_point
            and len(polygon) >= 2
        ):
            x0, y0 = polygon[0]
            xN, yN = polygon[-1]

            if abs(x0 - xN) < 1e-6 and abs(y0 - yN) < 1e-6:
                polygon = polygon[:-1]

        if len(polygon) < self.cfg.parser.min_points_per_instance:
            return None

        bbox_xyxy = self._polygon_to_bbox(polygon)
        area = self._polygon_area(polygon)

        if area <= 0:
            return None

        return InstanceAnnotation(
            class_id=class_id,
            polygon=polygon,
            instance_id=default_instance_id,
            area=area,
            bbox_xyxy=bbox_xyxy,
        )

    @staticmethod
    def _read_image_size(
        image_path: Path,
    ) -> tuple[int, int]:
        """
        Read image dimensions from disk.

        Returns:
            Tuple ``(width, height)``.
        """
        with Image.open(image_path) as im:
            width, height = im.size

        return width, height

    @staticmethod
    def _polygon_to_bbox(
        polygon: list[tuple[float, float]],
    ) -> tuple[float, float, float, float]:
        """
        Compute the axis-aligned bounding box enclosing a polygon.

        Returns:
            Bounding box in XYXY format.
        """
        xs = [p[0] for p in polygon]
        ys = [p[1] for p in polygon]

        return (
            min(xs),
            min(ys),
            max(xs),
            max(ys),
        )

    @staticmethod
    def _polygon_area(
        polygon: list[tuple[float, float]],
    ) -> float:
        """
        Compute polygon area using the shoelace formula.
        """
        if len(polygon) < 3:
            return 0.0

        area = 0.0
        n = len(polygon)

        for i in range(n):
            x1, y1 = polygon[i]
            x2, y2 = polygon[(i + 1) % n]

            area += x1 * y2 - x2 * y1

        return abs(area) * 0.5