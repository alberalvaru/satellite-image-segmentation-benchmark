# src/instseg/models/maskrcnn.py

from __future__ import annotations

import torch.nn as nn

from torchvision.models.detection import (
    MaskRCNN_ResNet50_FPN_Weights,
    maskrcnn_resnet50_fpn,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor


class MaskRCNNResNet50FPN(nn.Module):
    """
    Torchvision Mask R-CNN wrapper used in the instance segmentation benchmark.

    Design decisions
    ----------------
    - Image resizing is handled externally by the dataset and transform pipeline.
    - Input normalization is handled internally by Torchvision's
      GeneralizedRCNNTransform.
    - Model class convention:
        0 = background
        1 = building
        2 = road

    Parameters
    ----------
    num_classes : int
        Total number of classes, including background.

    pretrained : bool, default=True
        Whether to initialize the model with pretrained COCO weights.

    resize_size : int | None, default=768
        Target image size used throughout the benchmark. When provided,
        the model's internal resize policy is aligned with the dataset
        preprocessing pipeline.
    """

    def __init__(
        self,
        num_classes: int,
        pretrained: bool = True,
        resize_size: int | None = 768,
    ):
        super().__init__()

        weights = (
            MaskRCNN_ResNet50_FPN_Weights.DEFAULT
            if pretrained
            else None
        )

        self.model = maskrcnn_resnet50_fpn(
            weights=weights,
            weights_backbone=None if pretrained else None,
        )

        # ---------------------------------------------------------------------
        # Replace the classification and bounding-box prediction heads.
        # ---------------------------------------------------------------------
        in_features = (
            self.model.roi_heads.box_predictor.cls_score.in_features
        )

        self.model.roi_heads.box_predictor = FastRCNNPredictor(
            in_channels=in_features,
            num_classes=num_classes,
        )

        # ---------------------------------------------------------------------
        # Replace the mask prediction head.
        # ---------------------------------------------------------------------
        in_features_mask = (
            self.model.roi_heads.mask_predictor.conv5_mask.in_channels
        )

        hidden_layer = 256

        self.model.roi_heads.mask_predictor = MaskRCNNPredictor(
            in_channels=in_features_mask,
            dim_reduced=hidden_layer,
            num_classes=num_classes,
        )

        # ---------------------------------------------------------------------
        # Align the model's internal resize policy with the benchmark
        # preprocessing pipeline.
        #
        # The model retains its internal normalization while avoiding
        # additional resizing that could alter the configured benchmark
        # input resolution.
        # ---------------------------------------------------------------------
        if resize_size is not None:
            self.model.transform.min_size = (resize_size,)
            self.model.transform.max_size = resize_size
            self.model.transform.fixed_size = (
                resize_size,
                resize_size,
            )

    def forward(self, images, targets=None):
        """
        Forward pass.

        Training mode
        -------------
        model(images, targets) -> dict[str, Tensor]
            Dictionary containing the training losses.

        Evaluation mode
        ---------------
        model(images) -> list[dict]
            List of instance segmentation predictions.
        """

        if self.training:
            return self.model(images, targets)

        return self.model(images)