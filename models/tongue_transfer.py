"""A shared visual encoder with task-specific categorical heads."""
from torch import nn
from .classification import build_classification_model


def create_backbone(name, weights_path, feature_dim=128, pretrained=True):
    return build_classification_model(
        name, pretrained=pretrained, pretrained_weights_path=weights_path,
        feature_dim=feature_dim, image_size=224, num_constitution_classes=8, num_feature_labels=1,
    ).backbone


class TongueTransferModel(nn.Module):
    def __init__(self, backbone, task_sizes, dropout=0.1):
        super().__init__()
        self.backbone = backbone
        self.dropout = nn.Dropout(dropout)
        self.heads = nn.ModuleDict({name: nn.Linear(backbone.feature_dim, count) for name, count in task_sizes.items()})

    def forward(self, image):
        features = self.dropout(self.backbone.forward_features(image))
        return {name: head(features) for name, head in self.heads.items()}

    def set_warmup(self, enabled):
        for name, parameter in self.backbone.named_parameters():
            parameter.requires_grad_(not enabled or name.startswith('projection.'))
        if enabled:
            self.backbone.eval()

    def parameter_groups(self, backbone_lr, head_lr):
        encoder, projection = [], []
        for name, parameter in self.backbone.named_parameters():
            (projection if name.startswith('projection.') else encoder).append(parameter)
        return [{'params': encoder, 'lr': backbone_lr},
                {'params': projection + list(self.heads.parameters()), 'lr': head_lr}]
