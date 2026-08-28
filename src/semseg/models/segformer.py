# src/semseg/models/segformer.py
from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F

from transformers import SegformerConfig, SegformerForSemanticSegmentation


class SegFormer(nn.Module):
    def __init__(
        self,
        num_classes: int,
        pretrained: bool = True,
        model_name: str = "nvidia/segformer-b0-finetuned-ade-512-512",
        class_names: dict[int, str] | None = None,
        local_files_only: bool = False,
    ):
        super().__init__()

        # tidy labels (avoids warning id2label mismatch)
        if class_names is None:
            class_names = {i: f"class_{i}" for i in range(num_classes)}
        id2label = {int(i): str(n) for i, n in class_names.items()}
        label2id = {v: k for k, v in id2label.items()}

        if pretrained:
            self.model = SegformerForSemanticSegmentation.from_pretrained(
                model_name,
                num_labels=num_classes,
                id2label=id2label,
                label2id=label2id,
                ignore_mismatched_sizes=True,      # reinit classifier if ckpt has another head
                local_files_only=local_files_only  # if True, do not attempt to download
            )
        else:
            cfg = SegformerConfig.from_pretrained(model_name, local_files_only=local_files_only)
            cfg.num_labels = num_classes
            cfg.id2label = id2label
            cfg.label2id = label2id
            self.model = SegformerForSemanticSegmentation(cfg)

    def forward(self, x):
        out = self.model(pixel_values=x)
        logits = out.logits  # [B,C,h,w]
        if logits.shape[-2:] != x.shape[-2:]:
            logits = F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return logits