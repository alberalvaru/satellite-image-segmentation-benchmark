from __future__ import annotations

"""
Instance segmentation experiment suite.

Experimental design
-------------------
Seven experiments are executed:

    1. YOLO       at 640 px
    2. YOLO       at 768 px
    3. YOLO       at 1024 px
    4. Mask R-CNN at 640 px
    5. Mask R-CNN at 768 px
    6. Mask R-CNN at 1024 px
    7. RF-DETR Segmentation, without a resolution sweep because the
       effective input size is controlled internally by the framework.

Experimental constraints
------------------------
- All experiments are trained for 60 epochs.
- Data augmentation is disabled in every pipeline.
- The batch size is set to 2 for YOLO and Mask R-CNN.
- The batch size is set to 1 for RF-DETR Segmentation due to hardware
  limitations.
- Experiments are executed in a fixed order:
    1. YOLO at 640, 768, and 1024 px.
    2. Mask R-CNN at 640, 768, and 1024 px.
    3. RF-DETR Segmentation.

Implementation notes
--------------------
- YOLO input resolution is configured through ``img_size``.
- Mask R-CNN input resolution is configured through ``resize_size``.
- For RF-DETR Segmentation, ``resize_size`` is retained for subpipeline
  compatibility, while the effective internal model size is controlled
  by the framework.
- If an experiment fails, the exception is recorded and execution
  continues with the next experiment.
- The main execution block runs inside ``prevent_sleep(...)`` to prevent
  Windows from suspending the system during the experiment suite.
"""

import csv
import json
import traceback
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from src.config.yolo import YoloExperimentConfig
from src.config.instseg import InstSegConfig
from src.config.rt import RFDetrSegConfig

from src.yolo.runner import run_yolo_instseg
from src.instseg.runner import run_instseg
from src.rt.runner import run_rfdetr_seg
from src.utils.power import prevent_sleep


# -----------------------------------------------------------------------------
# Experimental design
# -----------------------------------------------------------------------------

YOLO_RESOLUTIONS = [640, 768, 1024]
MASKRCNN_RESOLUTIONS = [640, 768, 1024]

# Shared experimental constants.
FIXED_USE_AOIS = ["germany", "louisiana_east"]
FIXED_SEED = 0
FIXED_VAL_RATIO = 0.2
FIXED_EPOCHS = 60
FIXED_DEVICE = "cuda"

# Backend-specific batch sizes.
FIXED_BATCH_SIZE_YOLO = 2
FIXED_BATCH_SIZE_MASKRCNN = 2
FIXED_BATCH_SIZE_RFDETR = 1

# Directory used to store the reproducible experiment manifest.
MANIFEST_DIR = (
    Path("runs")
    / "instseg"
    / "experiment_manifests"
)
MANIFEST_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# -----------------------------------------------------------------------------
# Configuration helpers
# -----------------------------------------------------------------------------

def make_yolo_cfg(
    img_size: int,
) -> YoloExperimentConfig:
    """
    Build the YOLO configuration for a specified input resolution.

    Args:
        img_size:
            Square input resolution used by the YOLO training pipeline.

    Returns:
        YOLO experiment configuration with data augmentation disabled.
    """
    run_name = (
        f"instseg_yolo_res{img_size}_noaug"
    )

    return YoloExperimentConfig(
        # Dataset configuration.
        use_aois=list(FIXED_USE_AOIS),
        val_ratio=FIXED_VAL_RATIO,
        seed=FIXED_SEED,
        image_copy_format="tif",
        yolo_build_name=run_name,
        suppress_opencv_tiff_warnings=True,
        include_classes=[0, 1],
        class_names={
            0: "building",
            1: "road",
        },

        # Training configuration.
        model_name="yolo26m-seg.pt",
        img_size=img_size,
        export_size_mode="original",
        original_image_size=1300,
        epochs=FIXED_EPOCHS,
        save_period=1,
        batch_size=FIXED_BATCH_SIZE_YOLO,
        workers=0,
        device=FIXED_DEVICE,
        run_name=run_name,
        freeze=None,

        # Disable all data augmentation operations explicitly.
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,
        translate=0.0,
        scale=0.0,
        shear=0.0,
        perspective=0.0,
        fliplr=0.0,
        flipud=0.0,
        mosaic=0.0,
        close_mosaic=0,
        use_ultralytics_default_aug=False,
        erasing=0.0,
        mixup=0.0,
        cutmix=0.0,
        copy_paste=0.0,
        auto_augment=None,

        # Optional evaluation and inference settings.
        post_val_conf=None,
        post_val_iou=0.7,
        post_val_batch=1,
        simplify=None,
        retina_masks=None,
    )


# The instance segmentation runner does not provide an explicit switch
# for disabling early stopping. A patience value substantially larger
# than the epoch count effectively disables it.
def make_maskrcnn_cfg(
    resize_size: int,
) -> InstSegConfig:
    """
    Build the Mask R-CNN configuration for a specified input resolution.

    Args:
        resize_size:
            Square resolution applied by the external resize transform.

    Returns:
        Mask R-CNN experiment configuration with data augmentation
        effectively disabled.
    """
    run_name = (
        f"instseg_maskrcnn_res{resize_size}_noaug"
    )

    return InstSegConfig(
        # Experiment and dataset configuration.
        use_aois=list(FIXED_USE_AOIS),
        run_name=run_name,
        val_ratio=FIXED_VAL_RATIO,
        seed=FIXED_SEED,
        max_images_per_aoi=None,
        data_root="data",
        encoding="utf-8",

        # Class configuration.
        num_classes=3,
        txt_to_instseg={
            0: 1,
            1: 2,
        },
        txt_class_to_coco_category={
            0: 1,
            1: 2,
        },
        class_names={
            0: "background",
            1: "building",
            2: "road",
        },
        include_classes=[0, 1],

        # Model configuration.
        model_name="maskrcnn_resnet50_fpn",
        pretrained=True,
        trainable_backbone_layers=None,
        model_score_thresh=0.05,
        model_nms_thresh=0.5,
        model_detections_per_img=100,

        # Training configuration.
        epochs=FIXED_EPOCHS,
        patience=200,
        batch_size=FIXED_BATCH_SIZE_MASKRCNN,
        lr=1e-4,
        weight_decay=1e-4,
        momentum=0.9,
        optimizer="adamw",
        grad_clip_norm=0.0,
        device=FIXED_DEVICE,
        num_workers=0,
        pin_memory=True,
        drop_last=False,
        amp=True,
        runs_dir="runs",

        # Monitoring and evaluation metrics.
        monitor="bbox_map_5095",
        metric_score_thr=0.5,
        metric_mask_thr=0.5,
        coco_score_thr=0.001,

        # Image-size and crop configuration without augmentation.
        resize_size=resize_size,
        export_size_mode="resize",
        original_image_size=1300,
        crop_size=(resize_size, resize_size),
        crop_mode="none",
        rrc_scale=(0.6, 1.0),
        rrc_ratio=(0.9, 1.1),

        # Disable all data augmentation operations explicitly.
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
        mixup=0.0,
        cutmix=0.0,
        copy_paste=0.0,
        mosaic=0.0,
        close_mosaic=0,
        auto_augment=None,

        # Annotation parsing and export configuration.
        remove_duplicate_last_point=True,
        clamp_coords=True,
        min_points_per_instance=3,
        ignore_invalid_polygons=True,
    )


def make_rfdetr_cfg() -> RFDetrSegConfig:
    """
    Build the RF-DETR Segmentation experiment configuration.

    The framework controls the effective internal model resolution.
    The configured resize value is retained for compatibility with
    inference and dataset subpipelines.

    Returns:
        RF-DETR Segmentation experiment configuration with data
        augmentation disabled.
    """
    run_name = "instseg_rfdetr_seg_noaug"

    return RFDetrSegConfig(
        # Experiment and dataset configuration.
        data_root="data",
        use_aois=list(FIXED_USE_AOIS),
        run_name=run_name,
        rt_build_name=run_name,
        resize_size=768,  # Retained for inference subpipeline compatibility.
        val_ratio=FIXED_VAL_RATIO,
        seed=FIXED_SEED,
        max_images_per_aoi=None,

        # Class configuration.
        include_classes=[0, 1],
        class_names={
            0: "building",
            1: "road",
        },

        # Model configuration.
        model_name="rfdetr-seg-medium",
        pretrained=True,

        # Training configuration.
        epochs=FIXED_EPOCHS,
        batch_size=FIXED_BATCH_SIZE_RFDETR,
        grad_accum_steps=4,
        lr=1e-4,
        weight_decay=1e-4,
        num_workers=0,
        amp=True,
        device=FIXED_DEVICE,
        early_stopping=False,
        early_stopping_patience=10,
        early_stopping_min_delta=1e-3,
        runs_dir="runs",
        output_dir=None,
        checkpoint_interval=10,
        tensorboard=True,

        # Image-size and export configuration.
        img_size=768,
        image_copy_format="png",

        # Dataset and annotation parsing configuration.
        image_ext=".tif",
        label_ext=".txt",
        encoding="utf-8",
        ignore_invalid_polygons=True,
        remove_duplicate_last_point=True,
        clamp_coords=True,
        min_points_per_instance=3,

        # Disable all available augmentation parameters explicitly.
        fliplr=0.0,
        flipud=0.0,
        translate=0.0,
        scale=0.0,
        shear=0.0,
        perspective=0.0,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,
        erasing=0.0,
    )


# -----------------------------------------------------------------------------
# Experiment execution and manifest helpers
# -----------------------------------------------------------------------------

def iter_experiment_cfgs():
    """
    Yield experiment configurations in their prescribed execution order.

    Yields:
        Tuples containing the backend name, resolution group, and
        corresponding experiment configuration.
    """
    # 1) YOLO resolution sweep.
    for img_size in YOLO_RESOLUTIONS:
        yield (
            "yolo",
            img_size,
            make_yolo_cfg(img_size),
        )

    # 2) Mask R-CNN resolution sweep.
    for resize_size in MASKRCNN_RESOLUTIONS:
        yield (
            "maskrcnn",
            resize_size,
            make_maskrcnn_cfg(resize_size),
        )

    # 3) Single RF-DETR Segmentation experiment.
    yield (
        "rfdetr_seg",
        None,
        make_rfdetr_cfg(),
    )


def _cfg_to_manifest_row(
    backend: str,
    resolution: int | None,
    cfg: Any,
) -> dict[str, Any]:
    """
    Convert an experiment configuration into a manifest record.

    Args:
        backend:
            Model backend identifier.
        resolution:
            Resolution group used for the benchmark, or ``None`` when
            resolution is controlled internally by the framework.
        cfg:
            Experiment configuration.

    Returns:
        Dictionary containing the serialized configuration and benchmark
        metadata.
    """
    if is_dataclass(cfg):
        row = asdict(cfg)
    else:
        row = dict(vars(cfg))

    row["backend"] = backend
    row["resolution_group"] = resolution

    return row


def save_manifest(
    cfg_items: list[tuple[str, int | None, Any]],
) -> tuple[Path, Path]:
    """
    Save the complete experiment manifest in JSON and CSV formats.

    Args:
        cfg_items:
            Sequence of backend, resolution, and configuration tuples.

    Returns:
        Paths to the generated JSON and CSV manifest files.
    """
    manifest_rows = [
        _cfg_to_manifest_row(
            backend,
            resolution,
            cfg,
        )
        for backend, resolution, cfg in cfg_items
    ]

    json_path = (
        MANIFEST_DIR
        / "instseg_resolution_benchmark.json"
    )
    csv_path = (
        MANIFEST_DIR
        / "instseg_resolution_benchmark.csv"
    )

    json_path.write_text(
        json.dumps(
            manifest_rows,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    cols = [
        "backend",
        "run_name",
        "model_name",
        "resolution_group",
        "img_size",
        "resize_size",
        "epochs",
        "batch_size",
        "lr",
        "weight_decay",
        "optimizer",
        "seed",
        "val_ratio",
        "use_aois",
        "hsv_h",
        "hsv_s",
        "hsv_v",
        "translate",
        "scale",
        "shear",
        "perspective",
        "fliplr",
        "flipud",
        "mosaic",
        "erasing",
        "mixup",
        "cutmix",
        "copy_paste",
        "auto_augment",
        "crop_mode",
        "grad_accum_steps",
        "early_stopping",
    ]

    with csv_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=cols,
        )
        writer.writeheader()

        for row in manifest_rows:
            writer.writerow(
                {
                    k: row.get(k)
                    for k in cols
                }
            )

    return json_path, csv_path


def run_one_experiment(
    backend: str,
    cfg: Any,
):
    """
    Execute one experiment using the runner associated with its backend.

    Args:
        backend:
            Backend identifier.
        cfg:
            Experiment configuration.

    Returns:
        Backend-specific experiment output.

    Raises:
        ValueError:
            If the requested backend is unsupported.
    """
    if backend == "yolo":
        return run_yolo_instseg(cfg)

    if backend == "maskrcnn":
        return run_instseg(cfg)

    if backend == "rfdetr_seg":
        return run_rfdetr_seg(cfg)

    raise ValueError(
        f"Unsupported backend: {backend}"
    )


# -----------------------------------------------------------------------------
# Main entry point
# -----------------------------------------------------------------------------

def main() -> None:
    """
    Execute the complete instance segmentation benchmark suite.

    Configuration manifests are written before training begins. Individual
    experiment failures are recorded without interrupting the remaining
    experiments.
    """
    cfg_items = list(
        iter_experiment_cfgs()
    )

    json_manifest, csv_manifest = save_manifest(
        cfg_items
    )

    print("=" * 100)
    print("INSTANCE SEGMENTATION EXPERIMENT SUITE")
    print("=" * 100)
    print(
        f"Total experiments:       {len(cfg_items)}"
    )
    print(
        f"YOLO resolutions:        {YOLO_RESOLUTIONS}"
    )
    print(
        f"Mask R-CNN resolutions:  {MASKRCNN_RESOLUTIONS}"
    )
    print(
        "RF-DETR Segmentation:    "
        "1 experiment without a resolution sweep"
    )
    print(
        f"JSON manifest:           {json_manifest}"
    )
    print(
        f"CSV manifest:            {csv_manifest}"
    )
    print()

    failures: list[dict[str, str]] = []

    for i, (
        backend,
        resolution,
        cfg,
    ) in enumerate(
        cfg_items,
        start=1,
    ):
        print("-" * 100)
        print(
            f"[{i}/{len(cfg_items)}] "
            f"backend={backend} | "
            f"run_name={cfg.run_name}"
        )
        print(
            f"  model_name="
            f"{getattr(cfg, 'model_name', None)}"
        )
        print(
            f"  resolution_group={resolution} | "
            f"batch_size={getattr(cfg, 'batch_size', None)} | "
            f"epochs={getattr(cfg, 'epochs', None)}"
        )
        print(
            f"  seed={getattr(cfg, 'seed', None)} | "
            f"val_ratio={getattr(cfg, 'val_ratio', None)} | "
            f"use_aois={getattr(cfg, 'use_aois', None)}"
        )
        print(
            f"  augmentation: "
            f"hsv=("
            f"{getattr(cfg, 'hsv_h', None)}, "
            f"{getattr(cfg, 'hsv_s', None)}, "
            f"{getattr(cfg, 'hsv_v', None)}) | "
            f"geometry=("
            f"translate={getattr(cfg, 'translate', None)}, "
            f"scale={getattr(cfg, 'scale', None)}, "
            f"shear={getattr(cfg, 'shear', None)}, "
            f"perspective={getattr(cfg, 'perspective', None)}) | "
            f"flip=("
            f"{getattr(cfg, 'fliplr', None)}, "
            f"{getattr(cfg, 'flipud', None)}) | "
            f"mosaic={getattr(cfg, 'mosaic', None)} | "
            f"erasing={getattr(cfg, 'erasing', None)}"
        )
        print("-" * 100)

        try:
            out = run_one_experiment(
                backend,
                cfg,
            )

            print(
                f"[OK] Experiment completed: "
                f"{cfg.run_name} | output={out}"
            )

        except Exception as e:
            err = traceback.format_exc()

            failures.append(
                {
                    "backend": backend,
                    "run_name": cfg.run_name,
                    "error": str(e),
                    "traceback": err,
                }
            )

            print(
                f"[ERROR] Experiment failed: "
                f"{cfg.run_name} | {e}"
            )
            print(
                "[WARN] Execution will continue with the next experiment."
            )

    if failures:
        fail_json = (
            MANIFEST_DIR
            / "instseg_resolution_benchmark_failures.json"
        )

        fail_json.write_text(
            json.dumps(
                failures,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        print("\n" + "!" * 100)
        print(
            f"EXPERIMENT SUITE COMPLETED WITH FAILURES: "
            f"{len(failures)} experiment(s) failed."
        )
        print(
            f"Failure details saved to: {fail_json}"
        )
        print("!" * 100)

    else:
        print("\n" + "=" * 100)
        print(
            "INSTANCE SEGMENTATION EXPERIMENT SUITE "
            "COMPLETED SUCCESSFULLY"
        )
        print("=" * 100)


if __name__ == "__main__":
    with prevent_sleep(
        prevent_display=True
    ):
        main()