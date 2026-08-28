# src/instseg/schemas.py
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


@dataclass
class InstanceAnnotation:
    """
    Individual instance represented in pixel coordinates.
    """
    class_id: int
    polygon: List[tuple[float, float]]  # [(x1, y1), ..., (xn, yn)]
    instance_id: Optional[str] = None
    area: Optional[float] = None
    bbox_xyxy: Optional[tuple[float, float, float, float]] = None


@dataclass
class ImageAnnotation:
    """
    Anotaciones por imagen.
    """
    image_id: str
    image_path: Path
    width: int
    height: int
    instances: List[InstanceAnnotation] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return len(self.instances) == 0