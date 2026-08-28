from __future__ import annotations

import os
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from copy import deepcopy

from src.config.semseg import SemSegConfig
from src.semseg.runner import run_semseg


# =============================================================================
# EXPERIMENTS: SEMSEG BETA
# =============================================================================
# Controlled experimental benchmark for Dice loss with beta=1.5.
#
# IMPORTANT
# ---------
# The current configuration interface does not expose the beta or alpha
# parameters. To reproduce Dice beta=1.5 consistently, the loss function
# defined in src/semseg/train_semseg.py must be modified manually before
# launching these experiments.
#
# This script serves as a consistent experiment wrapper while preserving the
# existing configuration API.
# =============================================================================


# =============================================================================
# 1) Shared base configuration.
# =============================================================================
BASE = dict(
    # Dataset configuration
    use_aois=["germany", "louisiana_east"],
    max_images_per_aoi=None,
    val_ratio=0.2,
    seed=0,

    # Class configuration
    num_classes=3,
    txt_to_semseg={0: 1, 1: 2},
    class_names={0: "background", 1: "building", 2: "road"},
    ignore_index=None,

    # Model configuration
    pretrained=True,

    # Metrics and monitored score
    exclude_background_from_metrics=True,
    monitor="miou_nobg",

    # Input configuration
    resize_size=768,
    crop_mode="none",
    crop_size=(768, 768),

    # Normalization
    normalize="imagenet",

    # Training configuration
    epochs=100,
    patience=10,
    optimizer="adamw",
    lr=1e-4,
    weight_decay=1e-2,
    amp=True,

    # Output directories
    runs_dir="runs",

    # Baseline augmentation configuration (no augmentation)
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
# 2) HELPERS
# =============================================================================
def build_cfg(overrides: dict) -> SemSegConfig:
    """
    Build a SemSegConfig instance from the shared BASE configuration and
    user-provided overrides.
    """
    cfg_dict = deepcopy(BASE)
    cfg_dict.update(overrides)

    cfg = SemSegConfig(**cfg_dict)

    # Use a stable SegFormer checkpoint configuration.
    if cfg.model_name == "segformer":
        cfg.segformer_model_name = "nvidia/segformer-b0-finetuned-ade-512-512"
        cfg.segformer_local_files_only = False

    return cfg


def run_all(configs: list[SemSegConfig], continue_on_error: bool = True):
    for cfg in configs:
        try:
            print("\n" + "=" * 100)
            print(f"[RUN] {cfg.run_name} | model={cfg.model_name}")
            print("=" * 100)
            run_semseg(cfg)
        except Exception as e:
            print("\n" + "!" * 90)
            print(f"[ERROR] Run failed: {cfg.run_name} ({cfg.model_name})")
            print(e)
            print("!" * 90 + "\n")
            if not continue_on_error:
                raise


# =============================================================================
# 3) Beta=1.5 experiment battery.
# =============================================================================
def build_beta_configs(include_deeplab: bool = True) -> list[SemSegConfig]:
    configs: list[SemSegConfig] = []

    # ----------------------------------------------------------# Single-batch evaluation: CE + Dice (beta=1.5).
    #
    # Objective:
    #   Improve sensitivity for roads and other underrepresented classes.
    #
    # Methodological note:
    #   The dice_weight parameter enables the CE + Dice combination;
    #   however, beta=1.5 is not directly exposed through the current
    #   configuration system.
    #
    #   Before executing these experiments, manually update the loss
    #   implementation located at:
    #
    #       src/semseg/train_semseg.py
    #
    #   The loss definition must be modified explicitly to use beta=1.5.
    # -------------------------------------------------------------------------

    configs.append(build_cfg({
        "model_name": "unet_resnet34",
        "run_name": "semseg_res768_unet_dicebeta15",
        "dice_weight": 1.0,  # beta=1.5 requires a manual loss modification in src/semseg/train_semseg.py
        "ce_weight": None,
    }))

    configs.append(build_cfg({
        "model_name": "segformer",
        "run_name": "semseg_res768_segformer_dicebeta15",
        "dice_weight": 1.0,  # beta=1.5 requires a manual loss modification in src/semseg/train_semseg.py
        "ce_weight": None,
    }))

    if include_deeplab:
        configs.append(build_cfg({
            "model_name": "deeplabv3",
            "run_name": "semseg_res768_deeplabv3_dicebeta15",
            "dice_weight": 1.0,  # beta=1.5 requires a manual loss modification in src/semseg/train_semseg.py
            "ce_weight": None,
        }))

    return configs


def main():
    # False -> 2 runs (U-Net + SegFormer)
    # True -> 3 runs, including DeepLabV3
    INCLUDE_DEEPLAB = True

    configs = build_beta_configs(include_deeplab=INCLUDE_DEEPLAB)

    print("[INFO] SEMSEG BETA=1.5 EXPERIMENTS")
    print("[INFO] Please verify src/semseg/train_semseg.py manually before execution.")
    print(f"[INFO] Total prepared runs: {len(configs)}")
    for cfg in configs:
        print(f" - {cfg.run_name} | {cfg.model_name}")

    run_all(configs, continue_on_error=True)


if __name__ == "__main__":
    main()