from __future__ import annotations

"""
Semantic segmentation experiment benchmark.

Experimental design
-------------------
- Fixed input resolution: 768 (cfg.resize_size)
- Three architectures evaluated in the following order:
    * U-Net
    * SegFormer
    * DeepLabV3
- Experimental factors, evaluated in the following order for each model:
    1) dice_weight = 0.6  and lr = 2.5 * FIXED_LR
    2) dice_weight = 0.6  and lr = FIXED_LR
    3) dice_weight = 0.5  and lr = FIXED_LR
    4) dice_weight = 0.75 and lr = FIXED_LR

Controlled conditions
---------------------
- Identical data split      -> same seed and split procedure
- Fixed random seed         -> 0
- Fixed batch size          -> 2
- Fixed optimizer           -> AdamW
- Fixed weight decay        -> 1e-2
- Fixed number of epochs    -> 60
- Fixed normalization       -> ImageNet
- Fixed crop_mode           -> "none"
"""

from dataclasses import asdict
from pathlib import Path
import csv
import json

from src.config.semseg import SemSegConfig
from src.semseg.runner import run_semseg


# ------------------------------
# Experiment design
# ------------------------------
RESIZE_SIZE = 768

# Required execution order:
# 1) U-Net
# 2) SegFormer
# 3) DeepLabV3
MODELS = [
    "unet_resnet34",
    "segformer",
    "deeplabv3",
]

# Parameters fixed across the entire experiment benchmark.
FIXED_USE_AOIS = ["germany", "louisiana_east"]
FIXED_SEED = 0
FIXED_VAL_RATIO = 0.2
FIXED_BATCH_SIZE = 2
FIXED_EPOCHS = 60
FIXED_PATIENCE = 200
FIXED_LR = 1e-4
FIXED_WEIGHT_DECAY = 1e-2
FIXED_OPTIMIZER = "adamw"
FIXED_DEVICE = "cuda"
FIXED_NUM_WORKERS = 0
FIXED_AMP = True
FIXED_PRETRAINED = True

# SegFormer checkpoint configuration.
FIXED_SEGFORMER_MODEL_NAME = "nvidia/segformer-b0-finetuned-ade-512-512"
FIXED_SEGFORMER_LOCAL_FILES_ONLY = False

# Experiments listed in the required execution order.
EXPERIMENTS = [
    (0.6, 2.5 * FIXED_LR),
    (0.6, FIXED_LR),
    (0.5, FIXED_LR),
    (0.75, FIXED_LR),
]

# Directory used to store reproducible experiment manifests.
MANIFEST_DIR = Path("runs") / "semseg" / "experiment_manifests"
MANIFEST_DIR.mkdir(parents=True, exist_ok=True)


# -----------------------------------------------------------------------------
# Helper functions
# -----------------------------------------------------------------------------
def _crop_size_for_cfg(resize_size: int | None) -> tuple[int, int]:
    """
    Ensure that crop_size remains consistent with the fixed input resolution
    used throughout the experiment benchmark.
    """
    if resize_size is None:
        return (768, 768)

    size = int(resize_size)
    return (size, size)


def _short_model_name(model_name: str) -> str:
    return {
        "unet_resnet34": "unet",
        "deeplabv3": "deeplabv3",
        "segformer": "segformer",
    }.get(model_name, model_name)


def _format_dice_weight(dw: float) -> str:
    """
    Convert Dice weights as follows:

      0.5  -> '05'
      0.6  -> '06'
      0.75 -> '075'
      1.0  -> '10'

    This format is used to generate compact and stable run names.
    """
    return str(dw).replace(".", "")


def _format_lr(lr: float) -> str:
    """
    Convert learning rates as follows:

      1e-4    -> '00001'
      2.5e-4  -> '000025'

    This format is used to generate compact and stable run names.
    """
    s = f"{lr:.8f}".rstrip("0").rstrip(".")
    return s.replace(".", "")


def make_cfg(
    model_name: str,
    dice_weight: float,
    lr: float,
) -> SemSegConfig:
    short_name = _short_model_name(model_name)
    dice_tag = _format_dice_weight(dice_weight)
    lr_tag = _format_lr(lr)

    run_name = f"semseg_res{RESIZE_SIZE}_{short_name}_dice{dice_tag}_lr{lr_tag}"

    cfg = SemSegConfig(
        # EXPERIMENT / DATASET
        use_aois=list(FIXED_USE_AOIS),
        run_name=run_name,
        val_ratio=FIXED_VAL_RATIO,
        seed=FIXED_SEED,
        max_images_per_aoi=None,

        # MODEL
        model_name=model_name,
        pretrained=FIXED_PRETRAINED,
        segformer_model_name=FIXED_SEGFORMER_MODEL_NAME,
        segformer_local_files_only=FIXED_SEGFORMER_LOCAL_FILES_ONLY,

        # TRAINING
        epochs=FIXED_EPOCHS,
        patience=FIXED_PATIENCE,
        batch_size=FIXED_BATCH_SIZE,
        lr=lr,
        weight_decay=FIXED_WEIGHT_DECAY,
        optimizer=FIXED_OPTIMIZER,
        device=FIXED_DEVICE,
        num_workers=FIXED_NUM_WORKERS,
        amp=FIXED_AMP,

        # Loss configuration and experimental factor.
        dice_weight=float(dice_weight),

        # Fixed input resolution.
        resize_size=RESIZE_SIZE,

        # Preserve the crop configuration used in the preceding experiment suite.
        crop_mode="none",
        crop_size=_crop_size_for_cfg(RESIZE_SIZE),
        rrc_scale=(0.6, 1.0),
        rrc_ratio=(0.9, 1.1),

        # Standard ImageNet normalization.
        normalize="imagenet",

        # No additional colour augmentation.
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,

        # No additional geometric augmentation.
        translate=0.0,
        scale=0.0,
        shear=0.0,
        perspective=0.0,

        # Horizontal and vertical flips disabled.
        fliplr=0.0,
        flipud=0.0,

        # No additional visual regularization.
        erasing=0.0,

        # Composite augmentation methods disabled.
        mixup=0.0,
        cutmix=0.0,
        copy_paste=0.0,
        mosaic=0.0,
        close_mosaic=0,
        auto_augment=None,
    )
    return cfg


def iter_experiment_cfgs():
    """
    Yield experiment configurations in a deterministic model-first order.

    Execution order:

      U-Net:
        1) dice_weight=0.6,  lr=2.5*FIXED_LR
        2) dice_weight=0.6,  lr=FIXED_LR
        3) dice_weight=0.5,  lr=FIXED_LR
        4) dice_weight=0.75, lr=FIXED_LR

      SegFormer:
        Same experimental order.

      DeepLabV3:
        Same experimental order.
    """
    for model_name in MODELS:
        for dice_weight, lr in EXPERIMENTS:
            yield dice_weight, lr, make_cfg(
                model_name=model_name,
                dice_weight=dice_weight,
                lr=lr,
            )


def save_manifest(
    cfg_items: list[tuple[float, float, SemSegConfig]],
) -> tuple[Path, Path]:
    """
    Save the complete experiment benchmark as CSV and JSON files to provide
    a reproducible record of the experimental plan.
    """
    manifest_rows = []

    for dice_weight, lr, cfg in cfg_items:
        d = asdict(cfg)
        d["dice_weight_group"] = dice_weight
        d["lr_group"] = lr
        d["crop_size"] = list(d["crop_size"])
        manifest_rows.append(d)

    json_path = MANIFEST_DIR / "semseg_dice_lr_benchmark.json"
    csv_path = MANIFEST_DIR / "semseg_dice_lr_benchmark.csv"

    json_path.write_text(
        json.dumps(manifest_rows, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    cols = [
        "run_name",
        "model_name",
        "resize_size",
        "crop_mode",
        "crop_size",
        "dice_weight",
        "dice_weight_group",
        "lr",
        "lr_group",
        "seed",
        "val_ratio",
        "batch_size",
        "epochs",
        "optimizer",
        "weight_decay",
        "fliplr",
        "flipud",
        "translate",
        "scale",
        "shear",
        "perspective",
        "hsv_h",
        "hsv_s",
        "hsv_v",
        "erasing",
        "use_aois",
    ]

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for row in manifest_rows:
            row2 = {k: row.get(k) for k in cols}
            writer.writerow(row2)

    return json_path, csv_path


# -----------------------------------------------------------------------------
# Main entry point
# -----------------------------------------------------------------------------
def main() -> None:
    cfg_items = list(iter_experiment_cfgs())

    json_manifest, csv_manifest = save_manifest(cfg_items)

    print("=" * 100)
    print("SEMANTIC SEGMENTATION EXPERIMENT BENCHMARK")
    print("=" * 100)
    print(f"Total experiments:      {len(cfg_items)}")
    print(f"Fixed resolution:       {RESIZE_SIZE}")
    print(f"Model execution order:  {MODELS}")
    print(f"Experiment settings:    {EXPERIMENTS}")
    print(f"JSON manifest:          {json_manifest}")
    print(f"CSV manifest:           {csv_manifest}")
    print()

    for i, (dice_weight, lr, cfg) in enumerate(cfg_items, start=1):
        print("-" * 100)
        print(f"[{i}/{len(cfg_items)}] run_name={cfg.run_name}")
        print(f"  model_name={cfg.model_name}")
        print(
            f"  resize_size={cfg.resize_size} | crop_mode={cfg.crop_mode} | "
            f"dice_weight={cfg.dice_weight} | lr={cfg.lr}"
        )
        print(
            f"  batch_size={cfg.batch_size} | wd={cfg.weight_decay} | "
            f"epochs={cfg.epochs}"
        )
        print(
            f"  use_aois={cfg.use_aois} | seed={cfg.seed} | "
            f"val_ratio={cfg.val_ratio}"
        )
        print("-" * 100)

        run_semseg(cfg)

    print("\n" + "=" * 100)
    print("SEMANTIC SEGMENTATION BENCHMARK COMPLETED")
    print("=" * 100)


if __name__ == "__main__":
    main()