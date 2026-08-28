from __future__ import annotations

import torch
from torchvision.transforms import v2


def _labels_getter(inputs):
    """
    Return the target tensors that must be filtered consistently with
    the bounding boxes.

    The following tensors are included:

    - ``labels``, which is always required.
    - ``area``, when available.
    - ``iscrowd``, when available.
    """
    _img, target = inputs

    out = [target["labels"]]

    if "area" in target:
        out.append(target["area"])

    if "iscrowd" in target:
        out.append(target["iscrowd"])

    return out


def get_transforms(cfg, train: bool):
    """
    Build the torchvision v2 transformation pipeline for Mask R-CNN.

    Project-specific design decisions:

    - Image resizing is performed explicitly according to
      ``cfg.resize_size``.
    - No external normalization is applied.
    - Input normalization is handled internally by the model.

    ``ClampBoundingBoxes`` and ``SanitizeBoundingBoxes`` are applied at
    the end of the pipeline to prevent invalid or degenerate bounding
    boxes after geometric transformations.
    """
    t = []

    # 1) Apply the fixed external resize used by the benchmark.
    if getattr(cfg, "resize_size", None) is not None:
        t.append(
            v2.Resize(
                size=(cfg.resize_size, cfg.resize_size)
            )
        )

    # 2) Apply geometric transformations.
    # When tv_tensors are used, these operations are applied consistently
    # to images, bounding boxes, and masks.
    if train:
        if cfg.translate > 0 or cfg.scale > 0 or cfg.shear > 0:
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

    # 3) Apply random horizontal and vertical flips.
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

    # 4) Apply image-only color augmentation.
    if train:
        if cfg.hsv_h > 0 or cfg.hsv_s > 0 or cfg.hsv_v > 0:
            t.append(
                v2.ColorJitter(
                    brightness=cfg.hsv_v,
                    saturation=cfg.hsv_s,
                    hue=min(cfg.hsv_h, 0.5),
                )
            )

    # 5) Convert uint8 values in [0, 255] to float32 values in [0, 1].
    t.append(
        v2.ToDtype(
            torch.float32,
            scale=True,
        )
    )

    # 6) Do not apply external normalization.
    if getattr(cfg, "normalize", None) not in (None, "none"):
        raise ValueError(
            "External normalization is not used for Mask R-CNN instance "
            "segmentation. Input normalization is performed internally "
            "by the model."
        )

    # 7) Apply image-only random erasing.
    if train and cfg.erasing and cfg.erasing > 0:
        t.append(
            v2.RandomErasing(
                p=cfg.erasing
            )
        )

    # 8) Clamp and sanitize bounding boxes at the end of the pipeline.
    # ClampBoundingBoxes is applied before SanitizeBoundingBoxes to avoid
    # removing boxes unnecessarily. Per-instance masks are filtered
    # automatically when their leading dimension matches the number of
    # bounding boxes.
    t.append(v2.ClampBoundingBoxes())
    t.append(
        v2.SanitizeBoundingBoxes(
            min_size=1.0,
            min_area=1.0,
            labels_getter=_labels_getter,
        )
    )

    return v2.Compose(t)