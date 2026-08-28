# U-Net with a ResNet-34 encoder.
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet34, ResNet34_Weights

class ConvRelu(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.block(x)

class UpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.conv = ConvRelu(in_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)

class UNetResNet34(nn.Module):
    def __init__(self, num_classes: int = 2, pretrained: bool = True):
        super().__init__()

        weights = ResNet34_Weights.DEFAULT if pretrained else None
        base = resnet34(weights=weights)

        # Encoder (ResNet)
        self.stem = nn.Sequential(base.conv1, base.bn1, base.relu)  # /2
        self.pool = base.maxpool                                    # /4
        self.enc1 = base.layer1                                     # /4, 64
        self.enc2 = base.layer2                                     # /8, 128
        self.enc3 = base.layer3                                     # /16, 256
        self.enc4 = base.layer4                                     # /32, 512

        # Bottleneck
        self.center = ConvRelu(512, 512)

        # Decoder
        self.up4 = UpBlock(512, 512, 256)
        self.up3 = UpBlock(256, 256, 128)
        self.up2 = UpBlock(128, 128, 64)
        self.up1 = UpBlock(64, 64, 64)

        #  C=num_classes
        self.out_conv = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, x):
        s0 = self.stem(x)          # /2
        s1p = self.pool(s0)        # /4
        s1 = self.enc1(s1p)        # /4
        s2 = self.enc2(s1)         # /8
        s3 = self.enc3(s2)         # /16
        s4 = self.enc4(s3)         # /32

        c = self.center(s4)

        d4 = self.up4(c, s4)
        d3 = self.up3(d4, s3)
        d2 = self.up2(d3, s2)
        d1 = self.up1(d2, s1)

        logits = self.out_conv(d1)
        logits = F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return logits