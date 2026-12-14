"""RAVDESS video dataset loader for ViViT fine-tuning and offline augmentation."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from .load_dataset import _normalize_video_cthw
from .ravdess import in_split, parse_ravdess_filename
from .video_landmark_dataset import VideoAugment


class RAVDESSVideoDataset(Dataset):
    """Dataset for RAVDESS video tensors normalized to (C, T, H, W) in [-1, 1]."""

    def __init__(
        self,
        video_dir: str,
        split: str = "train",
        clip_len: int = 32,
        apply_augmentation: bool = False,
        oversample: bool = False,
        manifest_path: Optional[str] = None,
    ) -> None:
        super().__init__()
        if split.lower() not in ("train", "val", "test", "all"):
            raise ValueError("split must be one of: train, val, test, all")

        self.video_dir = Path(video_dir)
        self.manifest_path = Path(manifest_path) if manifest_path else None
        self.split = split.lower()
        self.clip_len = clip_len
        self.apply_augmentation = apply_augmentation
        self.oversample = oversample
        self.augment = VideoAugment()

        self.samples = self._build_samples()
        if not self.samples:
            raise RuntimeError(f"No video samples found in video_dir={self.video_dir} for split={self.split}")

        if self.oversample and self.split == "train":
            # Balance RAVDESS Neutral (half as many clips) with 20x vs 10x for other emotions.
            self.expanded_indices: List[int] = []
            for sample_idx, sample in enumerate(self.samples):
                repeat = 20 if sample["label_id"] == 0 else 10
                self.expanded_indices.extend([sample_idx] * repeat)
        else:
            self.expanded_indices = list(range(len(self.samples)))

    def _build_samples(self) -> List[Dict[str, object]]:
        manifest_path = self._resolve_manifest_path()
        if manifest_path is not None:
            samples = self._build_samples_from_manifest(manifest_path)
            if samples:
                return samples

        samples: List[Dict[str, object]] = []
        for video_path in sorted(self.video_dir.glob("*.npy")):
            if not in_split(video_path.name, self.split):
                continue
            parsed = parse_ravdess_filename(video_path.name)
            if parsed is None:
                continue
            _, label_id, _ = parsed
            samples.append({"video_path": video_path, "label_id": label_id})
        return samples

    def _resolve_manifest_path(self) -> Optional[Path]:
        if self.manifest_path is not None:
            return self.manifest_path if self.manifest_path.exists() else None
        candidate = self.video_dir.parent / "manifest.csv"
        return candidate if candidate.exists() else None

    def _build_samples_from_manifest(self, manifest_path: Path) -> List[Dict[str, object]]:
        samples: List[Dict[str, object]] = []
        with manifest_path.open("r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                video_path_str = row.get("video_aug_path") or row.get("video_path") or row.get("video")
                if not video_path_str:
                    continue
                video_path = Path(video_path_str)
                if not video_path.exists():
                    continue
                if not in_split(video_path.name, self.split):
                    continue
                parsed = parse_ravdess_filename(video_path.name)
                if parsed is None:
                    continue
                label_id_str = row.get("label_id")
                try:
                    label_id = int(label_id_str) if label_id_str not in (None, "") else parsed[1]
                except ValueError:
                    label_id = parsed[1]
                samples.append({"video_path": video_path, "label_id": label_id})
        return samples

    def __len__(self) -> int:
        return len(self.expanded_indices)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[self.expanded_indices[idx]]
        video_np = np.load(sample["video_path"], allow_pickle=False)
        video = _normalize_video_cthw(video_np)
        video = self._temporal_crop(video, target_t=self.clip_len)

        if self.apply_augmentation and self.split == "train":
            video = self.augment(video)

        return {
            "video": video,
            "label": torch.tensor(int(sample["label_id"]), dtype=torch.long),
        }

    def _temporal_crop(self, video: torch.Tensor, target_t: int) -> torch.Tensor:
        total_t = video.shape[1]
        if total_t <= 0:
            raise ValueError("Temporal dimension is zero after loading video")

        if total_t >= target_t:
            if self.split == "train":
                start = int(torch.randint(0, total_t - target_t + 1, (1,)).item())
            else:
                start = (total_t - target_t) // 2
            return video[:, start : start + target_t, :, :]

        pad_t = target_t - total_t
        video_pad = video[:, -1:, :, :].repeat(1, pad_t, 1, 1)
        return torch.cat([video, video_pad], dim=1)


def collate_video_fn(batch: Iterable[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    videos = torch.stack([item["video"] for item in batch], dim=0)
    labels = torch.stack([item["label"] for item in batch], dim=0)
    return {"video": videos, "label": labels}
