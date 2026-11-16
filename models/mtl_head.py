from __future__ import annotations

from torch import Tensor, nn


class MTLHead(nn.Module):
    """Shared multi-task head for constitution classification and tongue features."""

    def __init__(
        self,
        in_features: int,
        num_constitution_classes: int,
        num_feature_labels: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.constitution_head = nn.Linear(in_features, num_constitution_classes)
        self.feature_head = nn.Linear(in_features, num_feature_labels)

    def forward(self, features: Tensor) -> dict[str, Tensor]:
        features = self.dropout(features)
        return {
            "constitution_logits": self.constitution_head(features),
            "feature_logits": self.feature_head(features),
        }
