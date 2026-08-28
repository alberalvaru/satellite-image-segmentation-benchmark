from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Literal


@dataclass(slots=True)
class RFDetrSegConfig:
    """
    Configuration for the RF-DETR segmentation subpipeline.

    The builder exports COCO data under data/derived/rt/, preserving the
    historical directory name used by this project. RF-DETR expects train,
    valid, and test split names and an _annotations.coco.json file per split.
    """

    # ======================
    # EXP / DATASET
    # ======================
    data_root: str = "data"
    use_aois: List[str] = field(default_factory=lambda: ["germany"])
    run_name: str = "debug_rfdetr_seg"
    rt_build_name: Optional[str] = None
    resize_size: int = 768
    val_ratio: float = 0.2
    seed: int = 0
    max_images_per_aoi: Optional[int] = None

    # ======================
    # CLASES (labels origen)
    # txt original del proyecto:
    #   0=building, 1=road
    # RF-DETR/COCO export:
    #   category_id contiguos 1..K
    # ======================
    include_classes: List[int] = field(default_factory=lambda: [0, 1])
    class_names: Dict[int, str] = field(default_factory=lambda: {0: "building", 1: "road"})

    # ======================
    # MODEL
    # ======================
    model_name: str = "rfdetr-seg-medium"
    pretrained: bool = True

    # ======================
    # TRAINING
    # ======================
    epochs: int = 50
    batch_size: int = 1
    grad_accum_steps: int = 4
    lr: float = 1e-4
    weight_decay: float = 1e-4
    num_workers: int = 0
    amp: bool = True
    device: str = "cuda"

    # Early stopping propio de RF-DETR
    early_stopping: bool = False
    early_stopping_patience: int = 10
    early_stopping_min_delta: float = 1e-3

    # Logging / salidas
    runs_dir: str = "runs"
    output_dir: Optional[str] = None
    checkpoint_interval: int = 10
    tensorboard: bool = True
    # ======================
    # DATA AUGMENTATION (RF-DETR)
    # ======================
    # Presets oficiales de RF-DETR:
    #   - "default"      -> no pasar aug_config, usa el default del framework
    #                      (flip horizontal 50%)
    #   - "none"         -> aug_config={}
    #   - "aerial"       -> AUG_AERIAL
    #   - "conservative" -> AUG_CONSERVATIVE
    #   - "aggressive"   -> AUG_AGGRESSIVE
    #   - "industrial"   -> AUG_INDUSTRIAL
    aug_preset: str = "none"
    # ======================
    # IMAGE SIZE / EXPORT
    # ======================
    img_size: int = 768

    image_copy_format: Literal["tif", "png"] = "png"

    # ======================
    # DATASET / PARSER
    # ======================
    image_ext: str = ".tif"
    label_ext: str = ".txt"
    encoding: str = "utf-8"

    ignore_invalid_polygons: bool = True
    remove_duplicate_last_point: bool = True
    clamp_coords: bool = True
    min_points_per_instance: int = 3

    # ======================
    # AUG PLACEHOLDERS
    # ======================
    fliplr: float = 0.0
    flipud: float = 0.0
    translate: float = 0.0
    scale: float = 0.0
    shear: float = 0.0
    perspective: float = 0.0
    hsv_h: float = 0.0
    hsv_s: float = 0.0
    hsv_v: float = 0.0
    erasing: float = 0.0

    def __post_init__(self):
        if self.rt_build_name is None:
            self.rt_build_name = self.run_name

        if self.img_size <= 0:
            raise ValueError("img_size debe ser > 0")

        if not (0.0 <= float(self.val_ratio) < 1.0):
            raise ValueError("val_ratio debe estar en [0,1)")

        if self.batch_size <= 0:
            raise ValueError("batch_size debe ser > 0")

        if self.grad_accum_steps <= 0:
            raise ValueError("grad_accum_steps debe ser > 0")

        if self.image_copy_format not in ("tif", "png"):
            raise ValueError("image_copy_format debe ser 'tif' o 'png'")

        if len(self.include_classes) == 0:
            raise ValueError("include_classes no puede estar vacío")
        valid_aug_presets = {
            "default",
            "none",
            "aerial",
            "conservative",
            "aggressive",
            "industrial",
        }
        if self.aug_preset not in valid_aug_presets:
            raise ValueError(
                f"Invalid aug_preset: {self.aug_preset}. "
                f"Expected one of: {sorted(valid_aug_presets)}"
            )


# Backward-compatible name for existing callers.
RTDetrSegConfig = RFDetrSegConfig
