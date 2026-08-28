from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Tuple


@dataclass(slots=True)
class InstSegConfig:
    # =========================================================================
    # Experiment and dataset configuration
    # =========================================================================
    use_aois: List[str] = field(default_factory=lambda: ["germany"])
    run_name: str = "debug_instseg"

    val_ratio: float = 0.2
    seed: int = 0
    max_images_per_aoi: Optional[int] = None
    data_root: str = "data"
    encoding: str = "utf-8"

    # =========================================================================
    # Instance segmentation classes
    # =========================================================================
    # Project class convention:
    #   Model labels: 0 = background, 1 = building, 2 = road
    #   Source TXT labels: 0 = building, 1 = road
    num_classes: int = 3

    # Maps source TXT class identifiers to model class identifiers.
    txt_to_instseg: Dict[int, int] = field(
        default_factory=lambda: {0: 1, 1: 2}
    )

    # Maps source TXT class identifiers to COCO category identifiers.
    txt_class_to_coco_category: Dict[int, int] = field(
        default_factory=lambda: {0: 1, 1: 2}
    )

    class_names: Dict[int, str] = field(
        default_factory=lambda: {
            0: "background",
            1: "building",
            2: "road",
        }
    )

    # Classes to retain from the source TXT annotations. These identifiers
    # refer to the original TXT classes, not the final model labels.
    include_classes: List[int] = field(default_factory=lambda: [0, 1])

    # =========================================================================
    # Model configuration
    # =========================================================================
    # Model identifier expected by the model factory.
    model_name: str = "maskrcnn_resnet50_fpn"
    pretrained: bool = True
    trainable_backbone_layers: Optional[int] = None

    # Torchvision inference parameters. These values are applied when supported
    # by the selected model factory.
    model_score_thresh: float = 0.05
    model_nms_thresh: float = 0.5
    model_detections_per_img: int = 100

    # =========================================================================
    # Training configuration
    # =========================================================================
    epochs: int = 50
    patience: int = 200
    batch_size: int = 2
    lr: float = 1e-4
    weight_decay: float = 1e-4
    momentum: float = 0.9

    # Supported optimizers: "adamw", "adam", and "sgd".
    optimizer: str = "adamw"
    grad_clip_norm: float = 0.0

    device: str = "cuda"
    num_workers: int = 0
    pin_memory: bool = True
    drop_last: bool = False
    amp: bool = True

    runs_dir: str = "runs"

    # =========================================================================
    # Monitoring and evaluation metrics
    # =========================================================================
    # Bounding-box mAP averaged over IoU thresholds from 0.50 to 0.95 is used
    # by default to maintain comparability with the YOLO benchmark.
    monitor: Literal[
        "bbox_map_5095",
        "bbox_map50",
        "segm_map_5095",
        "segm_map50",
    ] = "bbox_map_5095"

    # Thresholds used for internal metric computation and quality control.
    metric_score_thr: float = 0.5
    metric_mask_thr: float = 0.5

    # Minimum confidence score used when exporting validation predictions to
    # the COCO results format. A low value prevents truncation of the
    # precision-recall curve.
    coco_score_thr: float = 0.001

    # =========================================================================
    # Image resizing and cropping
    # =========================================================================
    # Inputs are resized to a square resolution to enable comparable
    # experiments at resolutions such as 640, 768, and 1024 pixels.
    resize_size: Optional[int] = 1024

    # Controls whether exported predictions use the original image dimensions
    # or the resized dimensions.
    export_size_mode: Literal["original", "resize"] = "resize"
    original_image_size: int = 1300

    # Cropping and data augmentation are applied after resizing.
    crop_size: Tuple[int, int] = (768, 768)

    # Supported crop strategies: "none", "random", "random_resized", and
    # "center".
    crop_mode: Literal[
        "none",
        "random",
        "random_resized",
        "center",
    ] = "random_resized"

    # RandomResizedCrop scale and aspect-ratio ranges.
    rrc_scale: Tuple[float, float] = (0.6, 1.0)
    rrc_ratio: Tuple[float, float] = (0.9, 1.1)

    # =========================================================================
    # Image normalization
    # =========================================================================
    # Normalization is currently disabled because preprocessing requirements
    # depend on the selected model and its internal transform pipeline.
    #
    # normalize: Optional[str] = "imagenet"
    # imagenet_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    # imagenet_std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
    # custom_mean: Optional[Tuple[float, float, float]] = None
    # custom_std: Optional[Tuple[float, float, float]] = None

    # =========================================================================
    # Data augmentation
    # =========================================================================
    # Augmentation parameters follow the semantic segmentation and YOLO
    # configurations where equivalent transformations are available.

    # HSV color augmentation intensities.
    hsv_h: float = 0.0
    hsv_s: float = 0.0
    hsv_v: float = 0.0

    # Geometric augmentation parameters.
    # Translation is expressed as a fraction of the image width and height.
    translate: float = 0.0

    # Additional scaling range. For example, 0.2 produces scale factors in
    # the interval [0.8, 1.2].
    scale: float = 0.0

    # Shear angle in degrees.
    shear: float = 0.0

    # Perspective distortion magnitude. Typical values range from 0 to 0.001.
    perspective: float = 0.0

    # Horizontal and vertical flip probabilities.
    fliplr: float = 0.0
    flipud: float = 0.0

    # Image-only random erasing probability.
    erasing: float = 0.0

    # Mix-based augmentation options. These operations require explicit
    # handling of masks, bounding boxes, labels, and instance identifiers.
    mixup: float = 0.0
    cutmix: float = 0.0
    copy_paste: float = 0.0
    mosaic: float = 0.0
    close_mosaic: int = 0
    auto_augment: Optional[str] = None

    # =========================================================================
    # COCO export and annotation parsing
    # =========================================================================
    remove_duplicate_last_point: bool = True
    clamp_coords: bool = True
    min_points_per_instance: int = 3
    ignore_invalid_polygons: bool = True

    def __post_init__(self) -> None:
        """Validate configuration values after dataclass initialization."""

        # Validate image dimensions.
        if self.resize_size is not None and self.resize_size <= 0:
            raise ValueError(
                "resize_size must be None or a positive integer."
            )

        if self.crop_size[0] <= 0 or self.crop_size[1] <= 0:
            raise ValueError(
                "crop_size dimensions must be positive integers."
            )

        if self.original_image_size <= 0:
            raise ValueError(
                "original_image_size must be a positive integer."
            )

        # Validate training parameters.
        if self.batch_size <= 0:
            raise ValueError("batch_size must be greater than zero.")

        if self.epochs <= 0:
            raise ValueError("epochs must be greater than zero.")

        if self.patience < 0:
            raise ValueError("patience cannot be negative.")

        if self.lr <= 0:
            raise ValueError("lr must be greater than zero.")

        if self.weight_decay < 0:
            raise ValueError("weight_decay cannot be negative.")

        if self.grad_clip_norm < 0:
            raise ValueError("grad_clip_norm cannot be negative.")

        if self.num_classes < 2:
            raise ValueError("num_classes must be at least 2.")

        if not 0.0 <= self.val_ratio < 1.0:
            raise ValueError("val_ratio must be in the interval [0, 1).")

        if self.num_workers < 0:
            raise ValueError("num_workers cannot be negative.")

        # Validate optimizer selection.
        valid_optimizers = {"adamw", "adam", "sgd"}
        if self.optimizer.lower() not in valid_optimizers:
            raise ValueError(
                f"Invalid optimizer: {self.optimizer!r}. "
                f"Expected one of {sorted(valid_optimizers)}."
            )

        # Validate normalization settings when normalization is enabled.
        #
        # if self.normalize == "custom":
        #     if self.custom_mean is None or self.custom_std is None:
        #         raise ValueError(
        #             "custom_mean and custom_std are required when "
        #             "normalize='custom'."
        #         )

        # Validate evaluation thresholds.
        if not 0.0 <= self.metric_score_thr <= 1.0:
            raise ValueError(
                "metric_score_thr must be in the interval [0, 1]."
            )

        if not 0.0 <= self.metric_mask_thr <= 1.0:
            raise ValueError(
                "metric_mask_thr must be in the interval [0, 1]."
            )

        if not 0.0 <= self.coco_score_thr <= 1.0:
            raise ValueError(
                "coco_score_thr must be in the interval [0, 1]."
            )

        if not 0.0 <= self.model_score_thresh <= 1.0:
            raise ValueError(
                "model_score_thresh must be in the interval [0, 1]."
            )

        if not 0.0 <= self.model_nms_thresh <= 1.0:
            raise ValueError(
                "model_nms_thresh must be in the interval [0, 1]."
            )

        if self.model_detections_per_img <= 0:
            raise ValueError(
                "model_detections_per_img must be greater than zero."
            )

        # Validate the monitored evaluation metric.
        valid_monitors = {
            "bbox_map_5095",
            "bbox_map50",
            "segm_map_5095",
            "segm_map50",
        }

        if self.monitor not in valid_monitors:
            raise ValueError(
                f"Invalid monitor value: {self.monitor!r}. "
                f"Expected one of {sorted(valid_monitors)}."
            )

        # Validate image export settings.
        valid_export_size_modes = {"original", "resize"}
        if self.export_size_mode not in valid_export_size_modes:
            raise ValueError(
                f"Invalid export_size_mode: {self.export_size_mode!r}. "
                f"Expected one of {sorted(valid_export_size_modes)}."
            )

        # Validate the crop strategy.
        valid_crop_modes = {
            "none",
            "random",
            "random_resized",
            "center",
        }

        if self.crop_mode not in valid_crop_modes:
            raise ValueError(
                f"Invalid crop_mode: {self.crop_mode!r}. "
                f"Expected one of {sorted(valid_crop_modes)}."
            )

        # Validate RandomResizedCrop parameters.
        if not 0.0 < self.rrc_scale[0] <= self.rrc_scale[1]:
            raise ValueError(
                "rrc_scale must contain two positive values in "
                "ascending order."
            )

        if not 0.0 < self.rrc_ratio[0] <= self.rrc_ratio[1]:
            raise ValueError(
                "rrc_ratio must contain two positive values in "
                "ascending order."
            )

        # Validate augmentation probabilities.
        probability_parameters = {
            "fliplr": self.fliplr,
            "flipud": self.flipud,
            "erasing": self.erasing,
            "mixup": self.mixup,
            "cutmix": self.cutmix,
            "copy_paste": self.copy_paste,
            "mosaic": self.mosaic,
        }

        for parameter_name, parameter_value in probability_parameters.items():
            if not 0.0 <= parameter_value <= 1.0:
                raise ValueError(
                    f"{parameter_name} must be in the interval [0, 1]."
                )

        if not 0.0 <= self.translate <= 0.5:
            raise ValueError(
                "translate must be in the interval [0, 0.5]."
            )

        if self.scale < 0.0:
            raise ValueError("scale cannot be negative.")

        if self.perspective < 0.0:
            raise ValueError("perspective cannot be negative.")

        if self.close_mosaic < 0:
            raise ValueError("close_mosaic cannot be negative.")

        # Validate annotation parsing and COCO export parameters.
        if self.min_points_per_instance < 3:
            raise ValueError(
                "min_points_per_instance must be at least 3."
            )