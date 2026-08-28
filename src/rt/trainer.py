from __future__ import annotations

from pathlib import Path

from src.config.rt import RFDetrSegConfig


def _resolve_rfdetr_aug_config(cfg: RFDetrSegConfig):
    """
    Resolve cfg.aug_preset to an RF-DETR-compatible augmentation config.

        Returns:
            - None: do not pass aug_config; RF-DETR uses its internal default.
            - {}: disable augmentations.
            - dict: official preset imported from rfdetr.datasets.aug_config.
    """
    preset = str(getattr(cfg, "aug_preset", "none")).strip().lower()

    if preset == "default":
        return None

    if preset == "none":
        return {}

    try:
        from rfdetr.datasets.aug_config import (
            AUG_CONSERVATIVE,
            AUG_AGGRESSIVE,
            AUG_AERIAL,
            AUG_INDUSTRIAL,
        )
    except Exception as e:
        raise RuntimeError(
            "Could not import the RF-DETR augmentation presets "
            "(rfdetr.datasets.aug_config). Check that the installed rfdetr "
            "version supports aug_config."
        ) from e

    mapping = {
        "conservative": AUG_CONSERVATIVE,
        "aggressive": AUG_AGGRESSIVE,
        "aerial": AUG_AERIAL,
        "industrial": AUG_INDUSTRIAL,
    }

    if preset not in mapping:
        raise ValueError(
            f"Invalid aug_preset: {preset}. "
            "Expected one of: default|none|aerial|conservative|aggressive|industrial"
        )

    return mapping[preset]


def train_rfdetr_seg(cfg: RFDetrSegConfig, model, dataset_dir: str | Path, output_dir: str | Path) -> Path:
    """Train an RF-DETR segmentation model through its ``model.train`` API."""
    dataset_dir = Path(dataset_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_kwargs = {
        "dataset_dir": str(dataset_dir),
        "epochs": int(cfg.epochs),
        "batch_size": int(cfg.batch_size),
        "grad_accum_steps": int(cfg.grad_accum_steps),
        "lr": float(cfg.lr),
        "weight_decay": float(cfg.weight_decay),
        "num_workers": int(cfg.num_workers),
        "amp": bool(cfg.amp),
        "device": str(cfg.device),
        "output_dir": str(output_dir),
        "checkpoint_interval": int(cfg.checkpoint_interval),
        "tensorboard": bool(cfg.tensorboard),
        "early_stopping": bool(cfg.early_stopping),
        "early_stopping_patience": int(cfg.early_stopping_patience),
        "early_stopping_min_delta": float(cfg.early_stopping_min_delta),
    }

    # Resolve the selected RF-DETR augmentation preset.
    aug_config = _resolve_rfdetr_aug_config(cfg)
    if aug_config is not None:
        train_kwargs["aug_config"] = aug_config

    model.train(**train_kwargs)
    return output_dir


# Backward-compatible name for existing callers.
train_rtdetr_seg = train_rfdetr_seg
