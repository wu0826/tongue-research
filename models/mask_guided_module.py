from __future__ import annotations

import torch.nn.functional as F
from torch import Tensor, nn


class MaskGuidedModule(nn.Module):
    """Minimal mask-guided image gating module aligned with the project plan."""

    def forward(self, image: Tensor, mask: Tensor | None = None) -> Tensor:
        if mask is None:
            return image

        if mask.dim() == 3:
            mask = mask.unsqueeze(1)

        mask = mask.float()
        if mask.shape[-2:] != image.shape[-2:]:
            mask = F.interpolate(mask, size=image.shape[-2:], mode="nearest")

        if mask.shape[1] == 1 and image.shape[1] != 1:
            mask = mask.expand(-1, image.shape[1], -1, -1)

        return image * mask
