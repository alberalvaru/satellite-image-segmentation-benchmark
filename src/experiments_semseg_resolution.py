# src/semseg/run_experiments.py
from __future__ import annotations

"""
Semantic segmentation experiment benchmark.

Primary experimental factor
---------------------------
- Input resolution: 640 / 768 / 1024 (cfg.resize_size)

Controlled conditions
---------------------
- No cropping               -> crop_mode="none"
- No data augmentation      -> all augmentation parameters set to 0 or None
- Identical data split      -> same seed and split procedure
- Fixed random seed         -> 0
- Fixed batch size          -> 2
- Fixed optimizer           -> AdamW
- Fixed learning rate       -> 1e-4
- Fixed weight decay        -> 1e-2
- Fixed number of epochs    -> 60, unless modified below

Evaluated models
----------------
- U-Net
- DeepLabV3
- SegFormer
"""

from dataclasses import asdict
from pathlib import Path
import csv
import json

from src.config.semseg import SemSegConfig

# Update this import if the pipeline entry point has a different module path.
from src.semseg.runner import run_semseg


# ------------------------------
# Experiment design
# ------------------------------
RESOLUTIONS = [640, 768, 1024]
MODELS = [
    "unet_resnet34",
    "deeplabv3",
    "segformer",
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

# Directory used to store reproducible experiment manifests.
MANIFEST_DIR = Path("runs") / "semseg" / "experiment_manifests"
MANIFEST_DIR.mkdir(parents=True, exist_ok=True)


# -----------------------------------------------------------------------------
# Helper functions
# -----------------------------------------------------------------------------
def _canonical_crop_size_for_none(
    resize_size: int | None,
) -> tuple[int, int]:
    """
    Return a crop size consistent with the configured input resolution.

    Although crop_size is not used by the transformation pipeline when
    crop_mode="none", retaining a consistent value prevents ambiguity when
    inspecting experiment configurations and logs.
    """
    if resize_size is None:
        # Theoretical fallback; this experiment benchmark does not use it.
        return (768, 768)

    return (int(resize_size), int(resize_size))


def make_cfg(model_name: str, resize_size: int) -> SemSegConfig:
    # Generate a readable and stable run name.
    short_name = {
        "unet_resnet34": "unet",
        "deeplabv3": "deeplabv3",
        "segformer": "segformer",
    }.get(model_name, model_name)

    run_name = f"semseg_res{resize_size}_{short_name}"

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
        lr=FIXED_LR,
        weight_decay=FIXED_WEIGHT_DECAY,
        optimizer=FIXED_OPTIMIZER,
        device=FIXED_DEVICE,
        num_workers=FIXED_NUM_WORKERS,
        amp=FIXED_AMP,

        # Input resolution is the primary experimental factor.
        resize_size=resize_size,

        # Cropping disabled.
        crop_mode="none",
        crop_size=_canonical_crop_size_for_none(resize_size),
        rrc_scale=(0.6, 1.0),
        rrc_ratio=(0.9, 1.1),

        # Standard ImageNet normalization.
        normalize="imagenet",

        # Colour augmentation disabled.
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,

        # Geometric augmentation disabled.
        translate=0.0,
        scale=0.0,
        shear=0.0,
        perspective=0.0,

        # Horizontal and vertical flips disabled.
        fliplr=0.0,
        flipud=0.0,

        # Additional visual regularization disabled.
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
    Yield experiment configurations in a deterministic order, evaluating
    resolution first and model architecture second.
    """
    for resize_size in RESOLUTIONS:
        for model_name in MODELS:
            yield make_cfg(
                model_name=model_name,
                resize_size=resize_size,
            )


def save_manifest(
    cfgs: list[SemSegConfig],
) -> tuple[Path, Path]:
    """
    Save the complete experiment benchmark as CSV and JSON files to provide
    a reproducible record of the experimental plan.
    """
    manifest_rows = []

    for cfg in cfgs:
        d = asdict(cfg)
        d["crop_size"] = list(d["crop_size"])
        manifest_rows.append(d)

    json_path = MANIFEST_DIR / "semseg_resolution_benchmark.json"
    csv_path = MANIFEST_DIR / "semseg_resolution_benchmark.csv"

    json_path.write_text(
        json.dumps(manifest_rows, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Include the parameters most relevant to experimental comparison.
    cols = [
        "run_name",
        "model_name",
        "resize_size",
        "crop_mode",
        "crop_size",
        "seed",
        "val_ratio",
        "batch_size",
        "epochs",
        "optimizer",
        "lr",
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
    cfgs = list(iter_experiment_cfgs())

    json_manifest, csv_manifest = save_manifest(cfgs)

    print("=" * 100)
    print("SEMANTIC SEGMENTATION EXPERIMENT BENCHMARK")
    print("=" * 100)
    print(f"Total experiments: {len(cfgs)}")
    print(f"JSON manifest:     {json_manifest}")
    print(f"CSV manifest:      {csv_manifest}")
    print()

    for i, cfg in enumerate(cfgs, start=1):
        print("-" * 100)
        print(f"[{i}/{len(cfgs)}] run_name={cfg.run_name}")
        print(
            f"  model_name={cfg.model_name} | "
            f"resize_size={cfg.resize_size} | "
            f"crop_mode={cfg.crop_mode}"
        )
        print(
            f"  batch_size={cfg.batch_size} | "
            f"lr={cfg.lr} | "
            f"wd={cfg.weight_decay} | "
            f"epochs={cfg.epochs}"
        )
        print(
            f"  use_aois={cfg.use_aois} | "
            f"seed={cfg.seed} | "
            f"val_ratio={cfg.val_ratio}"
        )
        print("-" * 100)

        # Execute the semantic segmentation pipeline.
        run_semseg(cfg)

    print("\n" + "=" * 100)
    print("SEMANTIC SEGMENTATION BENCHMARK COMPLETED")
    print("=" * 100)


if __name__ == "__main__":
    main()