"""Actual torchvision CNN encoders, separate from the planned-model placeholders."""
from pathlib import Path

import torch
from torch import nn
from torchvision.models import resnet50, efficientnet_v2_s, convnext_tiny


class TorchvisionCNNBackbone(nn.Module):
    def __init__(self, model_name, in_channels=3, feature_dim=128, hidden_dim=32,
                 pretrained=False, pretrained_weights_path=None, image_size=224):
        super().__init__()
        if in_channels != 3:
            raise ValueError('Pretrained torchvision CNN encoders require RGB input')
        builders = {'resnet50': resnet50, 'efficientnet_v2_s': efficientnet_v2_s, 'convnext_tiny': convnext_tiny}
        self.model_name, self.feature_dim, self.in_channels = model_name, feature_dim, in_channels
        self.encoder = builders[model_name](weights=None)
        self.requested_pretrained = bool(pretrained)
        self.used_pretrained = False
        self.pretrained_weights_path = None
        if pretrained:
            if not pretrained_weights_path or not Path(pretrained_weights_path).is_file():
                raise FileNotFoundError(f'Local pretrained weights required for {model_name}: {pretrained_weights_path}')
            self.encoder.load_state_dict(torch.load(pretrained_weights_path, map_location='cpu', weights_only=True), strict=True)
            self.pretrained_weights_path = str(Path(pretrained_weights_path).resolve())
            self.used_pretrained = True
        if model_name == 'resnet50':
            dimensions = self.encoder.fc.in_features
            self.encoder.fc = nn.Identity()
        else:
            dimensions = self.encoder.classifier[-1].in_features
            # Retain ConvNeXt's pretrained LayerNorm and Flatten, and EfficientNet's dropout.
            self.encoder.classifier[-1] = nn.Identity()
        self.projection = nn.Linear(dimensions, feature_dim)

    def forward_features(self, image):
        return self.projection(self.encoder(image))

    def forward(self, image):
        return self.forward_features(image)

    def describe(self):
        return {'model_name': self.model_name, 'feature_dim': self.feature_dim,
                'requested_pretrained': self.requested_pretrained, 'used_pretrained': self.used_pretrained,
                'pretrained_weights_path': self.pretrained_weights_path, 'source': f'torchvision.models.{self.model_name}'}


class ResNet50Backbone(TorchvisionCNNBackbone):
    def __init__(self, **kwargs):
        super().__init__('resnet50', **kwargs)


class EfficientNetV2SBackbone(TorchvisionCNNBackbone):
    def __init__(self, **kwargs):
        super().__init__('efficientnet_v2_s', **kwargs)


class ConvNeXtTinyBackbone(TorchvisionCNNBackbone):
    def __init__(self, **kwargs):
        super().__init__('convnext_tiny', **kwargs)
