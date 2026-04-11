"""
Dataset and augmentation utilities for ViViT fine-tuning with MediaPipe Face Mesh.

This module keeps video tensors and landmarks synchronized during augmentation.
Expected returned video shape is (C, T, H, W), and landmarks shape is (T, N, D)
where D >= 2 and the first two channels are normalized x/y in [0, 1].
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TVF


# Curated left-right index pairs for MediaPipe Face Mesh. These pairs cover
# eyebrows, eyes, lips, and key facial contour regions used in FER.
# The mapping is symmetric and applied after horizontal flip.

#global variable
MEDIAPIPE_SYMMETRIC_PAIRS: Tuple[Tuple[int, int], ...] = (
    # Eye contours and eyelids.
    (33, 263),
    (7, 249),
    (163, 390),
    (144, 373),
    (145, 374),
    (153, 380),
    (154, 381),
    (155, 382),
    (133, 362),
    (173, 398),
    (157, 384),
    (158, 385),
    (159, 386),
    (160, 387),
    (161, 388),
    (246, 466),
    # Eyebrows.
    (46, 276),
    (53, 283),
    (52, 282),
    (65, 295),
    (55, 285),
    (70, 300),
    (63, 293),
    (105, 334),
    (66, 296),
    (107, 336),
    # Face contour / cheeks.
    (109, 338),
    (67, 297),
    (103, 332),
    (54, 284),
    (21, 251),
    (162, 389),
    (127, 356),
    (234, 454),
    (93, 323),
    (132, 361),
    (58, 288),
    (172, 397),
    (136, 365),
    (150, 379),
    (149, 378),
    (176, 400),
    (148, 377),
    # Nose / central-side correspondences.
    (64, 294),
    (98, 327),
    (97, 326),
    (45, 275),
    (220, 440),
    (115, 344),
    (48, 278),
    (49, 279),
    (131, 360),
    (134, 363),
    (51, 281),
    (3, 248),
    # Lip contours.
    (61, 291),
    (146, 375),
    (91, 181),
    (84, 314),
    (78, 308),
    (95, 324),
    (88, 318),
    (178, 402),
    (87, 317),
    (185, 409),
    (40, 270),
    (39, 269),
    (37, 267),
    (191, 415),
    (80, 310),
    (81, 311),
    (82, 312),
    (76, 306),
    (77, 307),
    (90, 320),
    (180, 404),
    (85, 315),
    # Iris points (available when refine_landmarks=True -> 478 landmarks).
    (468, 473),
    (469, 474),
    (470, 475),
    (471, 476),
    (472, 477),
)


@dataclass
class AugmentConfig:
    flip_p: float = 0.5
    rotate_p: float = 0.5
    max_rotate_deg: float = 10.0
    jitter_p: float = 0.5
    jitter_sigma: float = 0.005


class MediaPipeSafeVideoLandmarkAugment:
    """
    Apply synchronized augmentations to video (C,T,H,W) and landmarks (T,N,D).

    The same random decision/parameters are used on both modalities per sample.
    """

    def __init__(
        self,
        config: Optional[AugmentConfig] = None,
        symmetric_pairs: Sequence[Tuple[int, int]] = MEDIAPIPE_SYMMETRIC_PAIRS,
    ) -> None:
        self.config = config or AugmentConfig()
        self.symmetric_pairs = tuple(symmetric_pairs)

    def __call__(self, video: torch.Tensor, landmarks: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Draw randomness once so both modalities stay synchronized.
        do_flip = torch.rand(1).item() < self.config.flip_p
        do_rotate = torch.rand(1).item() < self.config.rotate_p
        do_jitter = torch.rand(1).item() < self.config.jitter_p
        angle_deg = float(torch.empty(1).uniform_(-self.config.max_rotate_deg, self.config.max_rotate_deg).item())

        if do_flip:
            video = self._horizontal_flip_video(video)
            landmarks = self._horizontal_flip_landmarks(landmarks)

        if do_rotate:
            video = self._rotate_video(video, angle_deg)
            landmarks = self._rotate_landmarks(landmarks, angle_deg)

        if do_jitter:
            landmarks = self._jitter_landmarks(landmarks)

        return video, landmarks

    def _horizontal_flip_video(self, video: torch.Tensor) -> torch.Tensor:
        return torch.flip(video, dims=(-1,))

    def _horizontal_flip_landmarks(self, landmarks: torch.Tensor) -> torch.Tensor:
        flipped = landmarks.clone()
        flipped[..., 0] = 1.0 - flipped[..., 0]

        num_landmarks = flipped.shape[1]
        index_map = torch.arange(num_landmarks, dtype=torch.long)
        for left_idx, right_idx in self.symmetric_pairs:
            if left_idx < num_landmarks and right_idx < num_landmarks:
                index_map[left_idx] = right_idx
                index_map[right_idx] = left_idx

        flipped = flipped[:, index_map, :]
        return flipped

    def _rotate_video(self, video: torch.Tensor, angle_deg: float) -> torch.Tensor:
        # TVF.rotate supports tensors shaped [..., H, W], so we use (T,C,H,W).
        tchw = video.permute(1, 0, 2, 3)
        rotated_tchw = TVF.rotate(
            tchw,
            angle=angle_deg,
            interpolation=InterpolationMode.BILINEAR,
            expand=False,
            fill=0.0,
        )
        return rotated_tchw.permute(1, 0, 2, 3).contiguous()

    def _rotate_landmarks(self, landmarks: torch.Tensor, angle_deg: float) -> torch.Tensor:
        rotated = landmarks.clone()

        theta = torch.deg2rad(torch.tensor(angle_deg, dtype=rotated.dtype, device=rotated.device))
        cos_t = torch.cos(theta)
        sin_t = torch.sin(theta)

        # Rotation around normalized image center (0.5, 0.5).
        rot = torch.tensor(
            [[cos_t, -sin_t], [sin_t, cos_t]],
            dtype=rotated.dtype,
            device=rotated.device,
        )

        coords = rotated[..., :2] - 0.5
        coords = torch.matmul(coords, rot.T)
        coords = coords + 0.5
        rotated[..., :2] = coords.clamp_(0.0, 1.0)
        return rotated

    def _jitter_landmarks(self, landmarks: torch.Tensor) -> torch.Tensor:
        jittered = landmarks.clone()
        noise = torch.randn_like(jittered[..., :2]) * self.config.jitter_sigma
        jittered[..., :2] = (jittered[..., :2] + noise).clamp_(0.0, 1.0)
        return jittered
