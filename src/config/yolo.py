# src/config/yolo.py

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Union, Dict, List, Any, Literal


@dataclass(slots=True)
class YoloExperimentConfig:
    # =========================================================================
    # Dataset configuration
    # =========================================================================

    # Short AOI identifiers (e.g. ["germany", "louisiana_east"]).
    use_aois: List[str]

    val_ratio: float = 0.2
    seed: int = 0

    # Image format used when copying images into the YOLO dataset structure.
    image_copy_format: str = "tif"  # "tif" or "png"

    # Output directory name under data/derived/yolo/.
    yolo_build_name: str = "build"

    suppress_opencv_tiff_warnings: bool = True

    include_classes: List[int] = field(
        default_factory=lambda: [0, 1]
    )

    class_names: Dict[int, str] = field(
        default_factory=lambda: {
            0: "building",
            1: "road",
        }
    )

    # =========================================================================
    # Training configuration
    # =========================================================================

    model_name: str = "yolo26m-seg.pt"

    img_size: int = 768

    export_size_mode: Literal["original", "resize"] = "original"

    original_image_size: int = 1300

    epochs: int = 50
    save_period: int = 1

    batch_size: int = 2
    workers: int = 0

    device: Optional[Union[int, str]] = 0

    run_name: str = "debug"

    # Number of backbone layers to freeze during training.
    freeze: int | None = None

    # =========================================================================
    # Data augmentation
    # =========================================================================

    hsv_h: float = 0.0
    hsv_s: float = 0.0
    hsv_v: float = 0.0

    translate: float = 0.0
    scale: float = 0.0
    shear: float = 0.0
    perspective: float = 0.0

    fliplr: float = 0.0
    flipud: float = 0.0

    mosaic: float = 0.0
    close_mosaic: int = 0

    # If enabled, Ultralytics default augmentation parameters are used.
    use_ultralytics_default_aug: bool = False

    erasing: float = 0.0
    mixup: float = 0.0
    cutmix: float = 0.0
    copy_paste: float = 0.0

    auto_augment: Optional[str] = None

    # =========================================================================
    # Optional diagnostic evaluation
    # =========================================================================

    post_val_conf: Optional[float] = None
    post_val_iou: float = 0.7
    post_val_batch: int = 1

    # =========================================================================
    # Optional segmentation controls
    # =========================================================================

    simplify: Optional[bool] = None
    retina_masks: Optional[bool] = None

    def __post_init__(self) -> None:
        # Basic configuration validation.

        if not self.use_aois:
            raise ValueError(
                "use_aois cannot be empty. "
                "Provide at least one AOI identifier "
                "(e.g. ['germany'])."
            )

        if any(c not in self.class_names for c in self.include_classes):
            raise ValueError(
                f"include_classes={self.include_classes} contains class "
                f"identifiers not present in class_names={self.class_names}"
            )

        # Keep class ordering deterministic.
        self.include_classes.sort()

    @property
    def nc(self) -> int:
        """Return the number of active classes."""

        return len(self.include_classes)

    def to_ultralytics_train_args(
        self,
        data_yaml: str | None = None,
        project_dir: str | None = None,
    ) -> Dict[str, Any]:
        """
        Build the argument dictionary passed to
        ``ultralytics.YOLO.train()``.

        Augmentation handling is centralized here to ensure
        consistent experiment configuration.
        """

        args: Dict[str, Any] = dict(
            data=data_yaml,
            imgsz=self.img_size,
            epochs=self.epochs,
            batch=self.batch_size,
            workers=self.workers,
            device=self.device,
            seed=self.seed,
            name=self.run_name,
            freeze=self.freeze,
            close_mosaic=self.close_mosaic,
        )

        # Apply segmentation-specific options only when explicitly set.
        if self.simplify is not None:
            args["simplify"] = self.simplify

        if self.retina_masks is not None:
            args["retina_masks"] = self.retina_masks

        # Explicitly pass augmentation parameters unless Ultralytics
        # default augmentation settings are enabled.
        if not self.use_ultralytics_default_aug:
            args.update(
                dict(
                    hsv_h=self.hsv_h,
                    hsv_s=self.hsv_s,
                    hsv_v=self.hsv_v,
                    translate=self.translate,
                    scale=self.scale,
                    shear=self.shear,
                    perspective=self.perspective,
                    fliplr=self.fliplr,
                    flipud=self.flipud,
                    mosaic=self.mosaic,
                    erasing=self.erasing,
                    mixup=self.mixup,
                    cutmix=self.cutmix,
                    copy_paste=self.copy_paste,
                    auto_augment=self.auto_augment,
                )
            )

        # Training output directory.
        if project_dir is not None:
            args["project"] = project_dir

        # Remove unset optional parameters.
        args = {k: v for k, v in args.items() if v is not None}

        return args