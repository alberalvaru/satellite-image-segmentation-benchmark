from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Literal


@dataclass(slots=True)
class SemSegConfig:
    # =========================================================================
    # Experiment and dataset configuration
    # =========================================================================
    use_aois: List[str] = field(default_factory=lambda: ["germany"])  # Short AOI identifiers
    run_name: str = "debug_semseg"

    val_ratio: float = 0.2
    seed: int = 0
    max_images_per_aoi: Optional[int] = None

    # =========================================================================
    # Semantic segmentation classes
    # =========================================================================
    # Project label convention:
    # 0 = background, 1 = building, 2 = road
    num_classes: int = 3

    txt_to_semseg: Dict[int, int] = field(
        default_factory=lambda: {0: 1, 1: 2}
    )

    class_names: Dict[int, str] = field(
        default_factory=lambda: {
            0: "background",
            1: "building",
            2: "road",
        }
    )

    ignore_index: Optional[int] = None
    exclude_background_from_metrics: bool = True

    # Metric used for model selection and early stopping.
    monitor: str = "miou_nobg"  # "miou_nobg" | "miou" | "mdice_nobg" | "mdice"

    # =========================================================================
    # Model configuration
    # =========================================================================

    # Semantic segmentation architecture.
    model_name: str = "unet_resnet34"  # "unet_resnet34" | "deeplabv3" | "segformer"

    # Generic pretrained-weight setting.
    pretrained: bool = True

    # Hugging Face checkpoint identifier used by SegFormer.
    segformer_model_name: str = "nvidia/segformer-b0-finetuned-ade-512-512"
    segformer_local_files_only: bool = False

    # Shared by U-Net, DeepLabV3, SegFormer, and other model factories.

    # =========================================================================
    # Training configuration
    # =========================================================================
    epochs: int = 60
    patience: int = 200
    batch_size: int = 2
    lr: float = 1e-4
    weight_decay: float = 1e-2

    # Supported optimizers: "adamw", "adam", and "sgd".
    optimizer: str = "adamw"

    device: str = "cuda"
    num_workers: int = 0
    amp: bool = True

    dice_weight: float = 0.0
    ce_weight: Optional[List[float]] = None

    runs_dir: str = "runs"

    # =========================================================================
    # Input resizing and cropping
    # =========================================================================
    # Source images are approximately 1300×1300 pixels. Experiments compare
    # 1024, 768, and 640 pixel inputs.

    # If specified, images are resized to (resize_size, resize_size)
    # before any cropping or augmentation is applied.

    # This configuration keeps comparisons with the YOLO imgsz parameter
    # straightforward.
    resize_size: Optional[int] = 1024

    # Cropping and augmentation are applied after resizing.
    crop_size: Tuple[int, int] = (768, 768)

    # The random_resized strategy applies scale and aspect-ratio jitter.
    crop_mode: Literal["none", "random", "random_resized", "center"] = "none"

    # RandomResizedCrop parameters.
    rrc_scale: Tuple[float, float] = (0.6, 1.0)
    rrc_ratio: Tuple[float, float] = (0.9, 1.1)

    # =========================================================================
    # Input normalization
    # =========================================================================
    # Normalization requirements depend on the selected model architecture.
    normalize: Optional[str] = "imagenet"  # None | "imagenet" | "custom"

    imagenet_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    imagenet_std: Tuple[float, float, float] = (0.229, 0.224, 0.225)

    custom_mean: Optional[Tuple[float, float, float]] = None
    custom_std: Optional[Tuple[float, float, float]] = None

    # =========================================================================
    # Data augmentation
    # =========================================================================

    # HSV color augmentation parameters.
    hsv_h: float = 0.0
    hsv_s: float = 0.0
    hsv_v: float = 0.0

    # Geometric augmentation parameters.
    translate: float = 0.0  # Fraction of image width and height (0.0–0.5).

    scale: float = 0.0  # Additional scaling range. For example, 0.2 produces scale factors in [0.8, 1.2].

    shear: float = 0.0  # Shear angle in degrees.

    perspective: float = 0.0  # Typical range: 0.0–0.001.

    # Horizontal and vertical flip probabilities.
    fliplr: float = 0.0
    flipud: float = 0.0

    # Image-only regularization.
    erasing: float = 0.0  # RandomErasing probability.

    # Mix-based augmentation parameters.
    # These options are reserved for future implementations since
    # semantic segmentation label mixing requires additional handling.
    mixup: float = 0.0
    cutmix: float = 0.0
    copy_paste: float = 0.0
    mosaic: float = 0.0
    close_mosaic: int = 0
    auto_augment: Optional[str] = None

    def __post_init__(self):
        if self.resize_size is not None and self.resize_size <= 0:
            raise ValueError(
                "resize_size must be None or a positive integer."
            )

        if self.crop_size[0] <= 0 or self.crop_size[1] <= 0:
            raise ValueError(
                "crop_size dimensions must be positive."
            )