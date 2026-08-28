from __future__ import annotations

import torch
from torchvision.transforms import v2


def get_transforms(cfg, train: bool):
    """
    Build the torchvision v2 transformation pipeline for semantic
    segmentation.

    The pipeline supports:

    - Configurable image resizing.
    - Random or deterministic cropping.
    - Geometric data augmentation during training.
    - Horizontal and vertical flips.
    - Color augmentation.
    - Model-specific input normalization.
    - Optional random erasing.

    Image and segmentation-mask transformations are applied consistently
    when using torchvision tv_tensors.

    Args:
        cfg:
            Semantic segmentation configuration.
        train:
            Whether to construct the training transformation pipeline.
            Stochastic augmentations are disabled during validation and
            testing.

    Returns:
        Composed torchvision v2 transformation pipeline.
    """
    t = []

    # 1) Resize inputs to the configured benchmark resolution.
    if cfg.resize_size is not None:
        t.append(
            v2.Resize(
                size=(cfg.resize_size, cfg.resize_size)
            )
        )

    # 2) Apply the configured cropping strategy.
    if train:
        if cfg.crop_mode == "random_resized":
            t.append(
                v2.RandomResizedCrop(
                    cfg.crop_size,
                    scale=cfg.rrc_scale,
                    ratio=cfg.rrc_ratio,
                )
            )
        elif cfg.crop_mode == "random":
            t.append(
                v2.RandomCrop(cfg.crop_size)
            )
        elif cfg.crop_mode == "center":
            t.append(
                v2.CenterCrop(cfg.crop_size)
            )
        elif cfg.crop_mode == "none":
            pass
        else:
            raise ValueError(
                f"Invalid crop_mode: {cfg.crop_mode}"
            )
    else:
        # Use deterministic center cropping during validation and testing.
        if cfg.crop_mode in (
            "random_resized",
            "random",
            "center",
        ):
            t.append(
                v2.CenterCrop(cfg.crop_size)
            )

    # 3) Apply YOLO-style geometric augmentations during training.
    if train:
        if (
            cfg.translate > 0
            or cfg.scale > 0
            or cfg.shear > 0
        ):
            scale_range = (
                (
                    max(0.0, 1.0 - cfg.scale),
                    1.0 + cfg.scale,
                )
                if cfg.scale > 0
                else None
            )

            t.append(
                v2.RandomAffine(
                    degrees=0,
                    translate=(
                        (cfg.translate, cfg.translate)
                        if cfg.translate > 0
                        else None
                    ),
                    scale=scale_range,
                    shear=(
                        cfg.shear
                        if cfg.shear > 0
                        else None
                    ),
                )
            )

        if cfg.perspective and cfg.perspective > 0:
            distortion = min(
                max(cfg.perspective * 1000.0, 0.0),
                1.0,
            )

            t.append(
                v2.RandomPerspective(
                    distortion_scale=distortion,
                    p=1.0,
                )
            )

    # 4) Apply random horizontal and vertical flips during training.
    if train:
        if cfg.fliplr > 0:
            t.append(
                v2.RandomHorizontalFlip(
                    p=cfg.fliplr
                )
            )

        if cfg.flipud > 0:
            t.append(
                v2.RandomVerticalFlip(
                    p=cfg.flipud
                )
            )

    # 5) Apply image-only color augmentation approximating HSV variation.
    if train:
        if (
            cfg.hsv_h > 0
            or cfg.hsv_s > 0
            or cfg.hsv_v > 0
        ):
            t.append(
                v2.ColorJitter(
                    brightness=cfg.hsv_v,
                    saturation=cfg.hsv_s,
                    hue=min(cfg.hsv_h, 0.5),
                )
            )

    # 6) Convert uint8 values in [0, 255] to float32 values in [0, 1],
    # then apply the configured model-specific normalization.
    t.append(
        v2.ToDtype(
            torch.float32,
            scale=True,
        )
    )

    if cfg.normalize == "imagenet":
        t.append(
            v2.Normalize(
                mean=list(cfg.imagenet_mean),
                std=list(cfg.imagenet_std),
            )
        )

    elif cfg.normalize == "custom":
        if (
            cfg.custom_mean is None
            or cfg.custom_std is None
        ):
            raise ValueError(
                "normalize='custom' requires cfg.custom_mean "
                "and cfg.custom_std"
            )

        t.append(
            v2.Normalize(
                mean=list(cfg.custom_mean),
                std=list(cfg.custom_std),
            )
        )

    elif cfg.normalize is None:
        pass

    else:
        raise ValueError(
            f"Invalid normalization mode: {cfg.normalize}"
        )

    # 7) Apply image-only random erasing during training.
    if (
        train
        and cfg.erasing
        and cfg.erasing > 0
    ):
        t.append(
            v2.RandomErasing(
                p=cfg.erasing
            )
        )

    return v2.Compose(t)