# src/semseg/models/factory.py
from __future__ import annotations

from src.config.semseg import SemSegConfig

import torch.nn as nn

def freeze_batchnorm(module: nn.Module):
    for m in module.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()
            for p in m.parameters():
                p.requires_grad = False
                
def apply_model_defaults(cfg: SemSegConfig) -> None:
    """
    Adjust cfg.normalize/custom_mean/custom_std depending on the model and if it is pretrained.
    We mutate cfg (simple and practical).
    """

    # Respect an explicitly configured normalization mode.
    if cfg.normalize is not None:
        return

    name = cfg.model_name.lower()

    # Do not force normalization for non-pretrained models.
    if not cfg.pretrained:
        cfg.normalize = None
        return

    # --- UNet ResNet34 (torchvision) ---
    if name == "unet_resnet34":
        try:
            from torchvision.models import ResNet34_Weights
            w = ResNet34_Weights.DEFAULT
            tr = w.transforms()
            cfg.normalize = "custom"
            cfg.custom_mean = tuple(tr.mean)
            cfg.custom_std = tuple(tr.std)
        except Exception:
            # fallback razonable
            cfg.normalize = "imagenet"
        return

    # --- DeepLabV3 ResNet50 (torchvision) ---
    if name == "deeplabv3":
        # DeepLabV3 uses a  ResNet50 pretrained backbone → ImageNet stats
        try:
            from torchvision.models.segmentation import DeepLabV3_ResNet50_Weights
            w = DeepLabV3_ResNet50_Weights.DEFAULT
            tr = w.transforms()
            cfg.normalize = "custom"
            cfg.custom_mean = tuple(tr.mean)
            cfg.custom_std = tuple(tr.std)
        except Exception:
            # safe fallback 
            cfg.normalize = "imagenet"
        return

    # --- SegFormer (transformers) ---
    if name == "segformer":
        # Prefer processor statistics without forcing a model download.
        try:
            from transformers import SegformerImageProcessor
            proc = SegformerImageProcessor.from_pretrained(
                cfg.segformer_model_name,
                local_files_only=cfg.segformer_local_files_only,
            )
            cfg.normalize = "custom"
            cfg.custom_mean = tuple(proc.image_mean)
            cfg.custom_std = tuple(proc.image_std)
        except Exception:
            # Most pretrained checkpoints use ImageNet-like statistics.
            cfg.normalize = "imagenet"
        return
    
    # Add new model families to this dispatch table.
    cfg.normalize = None


def build_semseg_model(cfg: SemSegConfig):
    name = cfg.model_name.lower()

    if name == "unet_resnet34":
        from src.semseg.models.unet_resnet34 import UNetResNet34
        return UNetResNet34(num_classes=cfg.num_classes, pretrained=cfg.pretrained)

    if name == "deeplabv3":
        from src.semseg.models.deeplabv3 import DeepLabV3
    
        model = DeepLabV3(
            num_classes=cfg.num_classes,
            pretrained=cfg.pretrained,
        )
    
        # DeepLabV3 with BatchNorm can fail with a small batch and no crop.
        # Standard solution: freeze BatchNorm layers.
        freeze_batchnorm(model)
    
        return model

    if name == "segformer":
        from src.semseg.models.segformer import SegFormer
        return SegFormer(
            num_classes=cfg.num_classes,
            pretrained=cfg.pretrained,
            model_name=cfg.segformer_model_name,
            class_names=getattr(cfg, "class_names", None),
            local_files_only=getattr(cfg, "segformer_local_files_only", False),
        )

    raise ValueError(f"Semseg model not supported: {cfg.model_name}")