"""Video-only geometric augmentations for ViViT fine-tuning (C, T, H, W)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TVF


@dataclass
class AugmentConfig:
    flip_p: float = 0.5
    rotate_p: float = 0.5
    max_rotate_deg: float = 10.0


class VideoAugment:
    """Apply random horizontal flip and small in-plane rotation to video (C, T, H, W)."""

    def __init__(self, config: Optional[AugmentConfig] = None) -> None:
        self.config = config or AugmentConfig()

    def __call__(self, video: torch.Tensor) -> torch.Tensor:
        if torch.rand(1).item() < self.config.flip_p:
            video = torch.flip(video, dims=(-1,))

        if torch.rand(1).item() < self.config.rotate_p:
            angle_deg = float(
                torch.empty(1).uniform_(-self.config.max_rotate_deg, self.config.max_rotate_deg).item()
            )
            tchw = video.permute(1, 0, 2, 3)
            rotated_tchw = TVF.rotate(
                tchw,
                angle=angle_deg,
                interpolation=InterpolationMode.BILINEAR,
                expand=False,
                fill=0.0,
            )
            video = rotated_tchw.permute(1, 0, 2, 3).contiguous()

        return video
