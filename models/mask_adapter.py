from __future__ import annotations

import torch.nn.functional as F
from torch import Tensor, nn


class MaskAdapter(nn.Module):
    """Minimal mask-adapter that injects pooled mask information into features."""

    def __init__(self, feature_dim: int) -> None:
        super().__init__()
        self.projection = nn.Linear(1, feature_dim)

    def forward(self, features: Tensor, mask: Tensor | None = None) -> Tensor:
        if mask is None:
            return features

        if mask.dim() == 3:
            mask = mask.unsqueeze(1)

        pooled_mask = F.adaptive_avg_pool2d(mask.float(), (1, 1)).flatten(1)
        if pooled_mask.shape[1] != 1:
            pooled_mask = pooled_mask.mean(dim=1, keepdim=True)

        return features + self.projection(pooled_mask)
