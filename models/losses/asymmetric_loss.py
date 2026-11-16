from __future__ import annotations

import torch
from torch import Tensor, nn


class AsymmetricLoss(nn.Module):
    """Minimal multi-label Asymmetric Loss implementation for the planned MTL setup."""

    def __init__(
        self,
        gamma_neg: float = 4.0,
        gamma_pos: float = 1.0,
        clip: float = 0.05,
        eps: float = 1e-8,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps
        self.reduction = reduction

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        targets = targets.float()
        probabilities = torch.sigmoid(logits)
        positive_probabilities = probabilities.clamp(min=self.eps, max=1.0)
        negative_probabilities = (1.0 - probabilities).clamp(min=self.eps, max=1.0)

        if self.clip > 0:
            negative_probabilities = (negative_probabilities + self.clip).clamp(max=1.0)

        positive_loss = targets * torch.log(positive_probabilities)
        negative_loss = (1.0 - targets) * torch.log(negative_probabilities)

        focus = (positive_probabilities * targets) + (negative_probabilities * (1.0 - targets))
        gamma = (self.gamma_pos * targets) + (self.gamma_neg * (1.0 - targets))
        loss = -(positive_loss + negative_loss) * torch.pow(1.0 - focus, gamma)

        if self.reduction == "sum":
            return loss.sum()
        if self.reduction == "none":
            return loss
        return loss.mean()
