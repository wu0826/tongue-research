"""Shared pooled encoder, unchanged categorical heads, and a positive-set auxiliary head.

This is a compact research adapter, not the DETR architecture or a complete detector.
"""
import torch
from torch import nn
from .tongue_transfer import TongueTransferModel


class MixedTongueModel(TongueTransferModel):
    def __init__(self, backbone, task_sizes, native_classes, num_queries=80, hidden_dim=128, dropout=.1):
        super().__init__(backbone, task_sizes, dropout)
        if min(native_classes, num_queries, hidden_dim) <= 0:
            raise ValueError('Auxiliary dimensions must be positive')
        self.queries = nn.Embedding(num_queries, hidden_dim)
        self.native_context = nn.Linear(backbone.feature_dim, hidden_dim)
        self.native_decoder = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim))
        self.native_classes = nn.Linear(hidden_dim, native_classes)
        self.native_boxes = nn.Linear(hidden_dim, 4)

    def forward(self, image):
        features = self.dropout(self.backbone.forward_features(image))
        native = self.native_decoder(self.native_context(features)[:, None, :] + self.queries.weight[None, :, :])
        raw = self.native_boxes(native).float().sigmoid()
        origin = raw[..., :2].clamp(max=1 - 1e-4)
        extent = (raw[..., 2:] * (1 - origin)).clamp(min=1e-4)
        return {'phenotype': {name: head(features) for name, head in self.heads.items()},
                'native_logits': self.native_classes(native), 'native_boxes': torch.cat([origin, origin + extent], -1)}

    def parameter_groups(self, backbone_lr, head_lr):
        # Include every new auxiliary parameter, without placing shared parameters twice.
        backbone_ids = {id(parameter) for parameter in self.backbone.parameters()}
        encoder, projection = [], []
        for name, parameter in self.backbone.named_parameters():
            (projection if name.startswith('projection.') else encoder).append(parameter)
        heads = [parameter for parameter in self.parameters() if id(parameter) not in backbone_ids]
        return [{'params': encoder, 'lr': backbone_lr}, {'params': projection + heads, 'lr': head_lr}]
