# src/instseg/models/factory.py

from __future__ import annotations


def build_instseg_model(cfg):
    """
    Build and return the instance segmentation model defined in the
    experiment configuration.

    This factory centralizes model instantiation while keeping the
    implementation of each architecture in its corresponding module.

    Supported models
    ----------------
    - maskrcnn_resnet50_fpn

    Parameters
    ----------
    cfg
        Instance segmentation configuration object.

    Returns
    -------
    torch.nn.Module
        Configured instance segmentation model.

    Raises
    ------
    ValueError
        If the requested model architecture is not supported.
    """

    name = cfg.model_name.lower()

    if name == "maskrcnn_resnet50_fpn":
        from src.instseg.models.maskrcnn import MaskRCNNResNet50FPN

        return MaskRCNNResNet50FPN(
            num_classes=cfg.num_classes,
            pretrained=cfg.pretrained,
            resize_size=cfg.resize_size,
        )

    raise ValueError(
        f"Unsupported instance segmentation model: {cfg.model_name}"
    )