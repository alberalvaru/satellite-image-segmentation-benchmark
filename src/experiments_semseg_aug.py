from __future__ import annotations

import os

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from copy import deepcopy

from src.config.semseg import SemSegConfig
from src.semseg.runner import run_semseg


# =============================================================================
# EXPERIMENTS: Semantic segmentation augmentation benchmark
# =============================================================================
#
# Controlled experiment suite for semantic segmentation.
#
# Objectives covered in this script:
#
#   1. Soft data augmentation (without cropping)
#   2. Geometric data augmentation (without cropping)
#   3. RandomResizedCrop without augmentation
#
# The goal is to isolate the effect of augmentation and cropping
# strategies while keeping the remaining experimental settings fixed.
#
# =============================================================================


# =============================================================================
# 1) Shared base configuration
# =============================================================================
#
# Only settings common to every exploration run are defined here.
#
BASE = dict(
    # Dataset.
    use_aois=["germany", "louisiana_east"],
    max_images_per_aoi=None,
    val_ratio=0.2,
    seed=0,

    # Classes.
    num_classes=3,
    txt_to_semseg={0: 1, 1: 2},
    class_names={
        0: "background",
        1: "building",
        2: "road",
    },
    ignore_index=None,

    # Model.
    pretrained=True,

    # Evaluation metrics and monitored score.
    exclude_background_from_metrics=True,
    monitor="miou_nobg",

    # Default input configuration for experiments without cropping.
    resize_size=768,
    crop_mode="none",
    crop_size=(768, 768),
    rrc_scale=(0.6, 1.0),
    rrc_ratio=(0.9, 1.1),

    # Input normalization.
    normalize="imagenet",

    # Training.
    epochs=60,
    patience=200,
    optimizer="adamw",
    lr=1e-4,
    weight_decay=1e-2,
    amp=True,

    # Loss configuration.
    dice_weight=0.0,
    ce_weight=None,

    # Output directories.
    runs_dir="runs",

    # Baseline configuration with no augmentation.
    hsv_h=0.0,
    hsv_s=0.0,
    hsv_v=0.0,
    translate=0.0,
    scale=0.0,
    shear=0.0,
    perspective=0.0,
    fliplr=0.0,
    flipud=0.0,
    erasing=0.0,
)


# =============================================================================
# 2) AUGMENTATION PROFILES
# =============================================================================

AUG_NONE = dict(
    hsv_h=0.0,
    hsv_s=0.0,
    hsv_v=0.0,
    translate=0.0,
    scale=0.0,
    shear=0.0,
    perspective=0.0,
    fliplr=0.0,
    flipud=0.0,
    erasing=0.0,
)

AUG_SOFT = dict(
    hsv_h=0.01,
    hsv_s=0.10,
    hsv_v=0.10,
    translate=0.03,
    scale=0.10,
    shear=3.0,
    perspective=0.0,
    fliplr=0.5,
    flipud=0.2,
    erasing=0.02,
)

AUG_GEOM = dict(
    hsv_h=0.0,
    hsv_s=0.0,
    hsv_v=0.0,
    translate=0.03,
    scale=0.08,
    shear=2.0,
    perspective=0.0,
    fliplr=0.5,
    flipud=0.2,
    erasing=0.0,
)


# =============================================================================
# 3) Configuration helpers
# =============================================================================

def build_cfg(
    overrides: dict,
) -> SemSegConfig:
    """
    Build a semantic segmentation configuration by combining the
    shared base settings with experiment-specific overrides.

    Args:
        overrides:
            Dictionary containing experiment-specific configuration
            values.

    Returns:
        Fully configured ``SemSegConfig`` instance.
    """
    cfg_dict = deepcopy(BASE)
    cfg_dict.update(overrides)

    cfg = SemSegConfig(**cfg_dict)

    # Use a stable SegFormer checkpoint configuration across all
    # experiments to ensure comparability.
    if cfg.model_name == "segformer":
        cfg.segformer_model_name = (
            "nvidia/segformer-b0-finetuned-ade-512-512"
        )
        cfg.segformer_local_files_only = False

    return cfg


def run_all(
    configs: list[SemSegConfig],
    continue_on_error: bool = True,
):
    """
    Execute a collection of semantic segmentation experiments.

    Args:
        configs:
            Experiment configurations.
        continue_on_error:
            Whether execution should continue after a failed run.
    """
    for cfg in configs:
        try:
            print("\n" + "=" * 100)
            print(
                f"[RUN] {cfg.run_name} | "
                f"model={cfg.model_name}"
            )
            print("=" * 100)

            run_semseg(cfg)

        except Exception as e:
            print("\n" + "!" * 90)
            print(
                f"[ERROR] Experiment failed: "
                f"{cfg.run_name} "
                f"({cfg.model_name})"
            )
            print(e)
            print("!" * 90 + "\n")

            if not continue_on_error:
                raise


# =============================================================================
# 4) Exploration benchmark
# =============================================================================

def build_exploration_configs(
    include_deeplab: bool = True,
) -> list[SemSegConfig]:
    """
    Build the semantic segmentation exploration benchmark.

    Experiment groups:
        1. Soft data augmentation.
        2. Geometric augmentation.
        3. RandomResizedCrop without augmentation.

    Args:
        include_deeplab:
            Whether DeepLabV3 configurations should be included.

    Returns:
        List of experiment configurations.
    """
    configs: list[SemSegConfig] = []

    # -------------------------------------------------------------------------
    # BLOCK 1 — SOFT DATA AUGMENTATION (NO CROPPING)
    # -------------------------------------------------------------------------

    configs.append(
        build_cfg(
            {
                **deepcopy(AUG_SOFT),
                "model_name": "unet_resnet34",
                "run_name": "semseg_res768_unet_augsoft",
            }
        )
    )

    configs.append(
        build_cfg(
            {
                **deepcopy(AUG_SOFT),
                "model_name": "segformer",
                "run_name": "semseg_res768_segformer_augsoft",
            }
        )
    )

    if include_deeplab:
        configs.append(
            build_cfg(
                {
                    **deepcopy(AUG_SOFT),
                    "model_name": "deeplabv3",
                    "run_name": "semseg_res768_deeplabv3_augsoft",
                }
            )
        )

    # -------------------------------------------------------------------------
    # BLOCK 2 — GEOMETRIC DATA AUGMENTATION (NO CROPPING)
    # -------------------------------------------------------------------------

    configs.append(
        build_cfg(
            {
                **deepcopy(AUG_GEOM),
                "model_name": "unet_resnet34",
                "run_name": "semseg_res768_unet_auggeom",
            }
        )
    )

    configs.append(
        build_cfg(
            {
                **deepcopy(AUG_GEOM),
                "model_name": "segformer",
                "run_name": "semseg_res768_segformer_auggeom",
            }
        )
    )

    if include_deeplab:
        configs.append(
            build_cfg(
                {
                    **deepcopy(AUG_GEOM),
                    "model_name": "deeplabv3",
                    "run_name": "semseg_res768_deeplabv3_auggeom",
                }
            )
        )

    # -------------------------------------------------------------------------
    # BLOCK 3 — RANDOMRESIZEDCROP WITHOUT AUGMENTATION
    # -------------------------------------------------------------------------
    #
    # This experiment isolates the effect of RandomResizedCrop while
    # disabling all other augmentation operations.
    #
    rrc_overrides = dict(
        resize_size=None,
        crop_mode="random_resized",
        epochs=60,
        patience=200,
    )

    configs.append(
        build_cfg(
            {
                **deepcopy(AUG_NONE),
                **rrc_overrides,
                "model_name": "unet_resnet34",
                "run_name": "semseg_res768_unet_rrc",
            }
        )
    )

    configs.append(
        build_cfg(
            {
                **deepcopy(AUG_NONE),
                **rrc_overrides,
                "model_name": "segformer",
                "run_name": "semseg_res768_segformer_rrc",
            }
        )
    )

    if include_deeplab:
        configs.append(
            build_cfg(
                {
                    **deepcopy(AUG_NONE),
                    **rrc_overrides,
                    "model_name": "deeplabv3",
                    "run_name": "semseg_res768_deeplabv3_rrc",
                }
            )
        )

    return configs


def main():
    """
    Build and execute the semantic segmentation exploration benchmark.
    """
    # False -> 6 runs (U-Net + SegFormer)
    # True  -> 9 runs (including DeepLabV3)
    INCLUDE_DEEPLAB = True

    configs = build_exploration_configs(
        include_deeplab=INCLUDE_DEEPLAB
    )

    print(
        f"[INFO] Total prepared runs: "
        f"{len(configs)}"
    )

    for cfg in configs:
        print(
            f" - {cfg.run_name} | "
            f"{cfg.model_name}"
        )

    run_all(
        configs,
        continue_on_error=True,
    )


if __name__ == "__main__":
    main()