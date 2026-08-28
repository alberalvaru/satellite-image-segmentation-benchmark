import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.segmentation import deeplabv3_resnet50, DeepLabV3_ResNet50_Weights


class DeepLabV3(nn.Module):
    def __init__(self, num_classes: int, pretrained: bool = True):
        super().__init__()

        weights = DeepLabV3_ResNet50_Weights.DEFAULT if pretrained else None
        self.model = deeplabv3_resnet50(weights=weights)

        # Replace final classifier
        in_ch = self.model.classifier[-1].in_channels
        self.model.classifier[-1] = nn.Conv2d(in_ch, num_classes, kernel_size=1)

    def forward(self, x):
        # torchvision returns dict
        out = self.model(x)["out"]   # [B, C, h, w]

        # Upsample to the input resolution.
        if out.shape[-2:] != x.shape[-2:]:
            out = F.interpolate(out, size=x.shape[-2:], mode="bilinear", align_corners=False)

        return out
