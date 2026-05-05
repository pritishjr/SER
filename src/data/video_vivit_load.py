"""
This module builds and loads the augmented dataset from the 
video_landmark_dataset.py module.
"""

from __future__ import annotations
from typing import List, DefaultDict, Dict, Tuple, Iterable, Optional, Sequence
import csv

import os
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from .video_landmark_dataset import MediaPipeSafeVideoLandmarkAugment

class RAVDESSVideoLandmarkDataset(Dataset):
    """
    Dataset for FER with video tensors and MediaPipe landmarks.

    Requirements implemented:
    - Oversampling in __init__ via expanded index list:
      Neutral class (ID 1) repeated 20x, all others 10x.
    - Random temporal crop to T=32 in __getitem__.
    - Synchronized MediaPipe-safe augmentations on video+landmarks.
    - Output dict: {'video', 'landmarks', 'label'}.
    """

    def __init__(
        self,
        video_dir: str,
        landmark_dir: str,
        split: str = "train",
        clip_len: int = 32,
        apply_augmentation: bool = True,
        manifest_path: Optional[str] = None,
    ) -> None:
        super().__init__()

        self.video_dir = Path(video_dir)
        self.landmark_dir = Path(landmark_dir)
        self.manifest_path = Path(manifest_path) if manifest_path else None
        self.split = split.lower()
        self.clip_len = clip_len
        self.apply_augmentation = apply_augmentation
        self.augment = MediaPipeSafeVideoLandmarkAugment()

        self.samples = self._build_samples()
        if len(self.samples) == 0:
            raise RuntimeError(
                f"No paired samples found in video_dir={self.video_dir} and landmark_dir={self.landmark_dir}"
            )

        # Expanded index list for oversampling.
        # Only apply oversampling for the `train` split. For eval splits we want a
        # single deterministic entry per source sample to avoid duplicating
        # validation/test data.
        if self.split == "train":
            self.expanded_indices: List[int] = []
            for sample_idx, sample in enumerate(self.samples):
                repeat = 20 if sample["label_id"] == 0 else 10
                self.expanded_indices.extend([sample_idx] * repeat)
        else:
            # One-to-one mapping for eval/test/all: each sample appears once.
            self.expanded_indices = list(range(len(self.samples)))

    def _build_samples(self) -> List[Dict[str, object]]:
        manifest_path = self._resolve_manifest_path()
        if manifest_path is not None:
            samples = self._build_samples_from_manifest(manifest_path)
            if samples:
                return samples

        video_paths = sorted(self.video_dir.glob("*.npy"))

        samples: List[Dict[str, object]] = []
        for video_path in video_paths:
            landmark_path = self.landmark_dir / video_path.name
            if not landmark_path.exists():
                continue

            stem = video_path.stem
            # Augmented files are named like "..._aug_001"; labels come from the base stem.
            base_stem = stem.split("_aug_", 1)[0]
            parts = base_stem.split("-")
            if len(parts) < 7:
                continue

            try:
                emotion_id = int(parts[2])
                actor_id = int(parts[6])
            except ValueError:
                continue

            if not self._keep_for_split(actor_id):
                continue

            samples.append(
                {
                    "video_path": video_path,
                    "landmark_path": landmark_path,
                    "emotion_id": emotion_id,
                    "label_id": emotion_id - 1,
                }
            )

        return samples

    def _resolve_manifest_path(self) -> Optional[Path]:
        if self.manifest_path is not None:
            return self.manifest_path if self.manifest_path.exists() else None
        candidate = self.video_dir.parent / "manifest.csv"
        if candidate.exists():
            return candidate
        return None

    def _build_samples_from_manifest(self, manifest_path: Path) -> List[Dict[str, object]]:
        samples: List[Dict[str, object]] = []

        with manifest_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                video_path_str = row.get("video_aug_path") or row.get("video_path") or row.get("video")
                landmark_path_str = row.get("landmark_aug_path") or row.get("landmark_path") or row.get("landmarks")
                if not video_path_str or not landmark_path_str:
                    continue

                video_path = Path(video_path_str)
                landmark_path = Path(landmark_path_str)
                if not video_path.exists() or not landmark_path.exists():
                    continue

                stem = video_path.stem
                base_stem = stem.split("_aug_", 1)[0]
                parts = base_stem.split("-")
                if len(parts) < 7:
                    continue

                try:
                    emotion_id = int(parts[2])
                    actor_id = int(parts[6])
                except ValueError:
                    continue

                if not self._keep_for_split(actor_id):
                    continue

                label_id_str = row.get("label_id")
                if label_id_str is not None and label_id_str != "":
                    try:
                        label_id = int(label_id_str)
                    except ValueError:
                        label_id = emotion_id - 1
                else:
                    label_id = emotion_id - 1

                samples.append(
                    {
                        "video_path": video_path,
                        "landmark_path": landmark_path,
                        "emotion_id": emotion_id,
                        "label_id": label_id,
                    }
                )

        return samples

    def _keep_for_split(self, actor_id: int) -> bool:
        # Mirrors the existing split policy used in this repository.
        if self.split == "train":
            return actor_id <= 20
        if self.split == "val":
            return 20 < actor_id <= 22
        if self.split == "test":
            return actor_id > 22
        if self.split == "all":
            return True
        raise ValueError("split must be one of: train, val, test, all")

    def __len__(self) -> int:
        return len(self.expanded_indices)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        base_idx = self.expanded_indices[idx]
        sample = self.samples[base_idx]

        video = self._load_video(sample["video_path"])
        landmarks = self._load_landmarks(sample["landmark_path"])

        video = self._to_video_cthw(video)
        landmarks = self._to_landmark_tnd(landmarks, expected_t=video.shape[1], h=video.shape[2], w=video.shape[3])

        video, landmarks = self._random_temporal_crop(video, landmarks, target_t=self.clip_len)

        if self.apply_augmentation and self.split == "train":
            video, landmarks = self.augment(video, landmarks)

        label = torch.tensor(int(sample["label_id"]), dtype=torch.long)

        return {
            "video": video,
            "landmarks": landmarks,
            "label": label,
        }

    def _load_video(self, video_path: Path) -> np.ndarray:
        return np.load(video_path, allow_pickle=False)

    def _load_landmarks(self, landmark_path: Path) -> np.ndarray:
        arr = np.load(landmark_path, allow_pickle=False)
        if isinstance(arr, np.lib.npyio.NpzFile):
            # Common keys for landmark arrays.
            for key in ("landmarks", "landmark", "face_landmarks", "lms"):
                if key in arr:
                    return arr[key]
            raise KeyError(f"No landmark key found in {landmark_path}")
        return arr

    #this supports all the forms of input sizes
    def _to_video_cthw(self, video: np.ndarray) -> torch.Tensor:
        # Accepts (T,H,W,C), (T,C,H,W), or (C,T,H,W) and returns (C,T,H,W).
        if video.ndim != 4:
            raise ValueError(f"Expected video with 4 dims, got shape {video.shape}")

        if video.shape[-1] in (1, 3):
            # (T,H,W,C) -> (C,T,H,W)
            video = np.transpose(video, (3, 0, 1, 2))
        elif video.shape[1] in (1, 3):
            # (T,C,H,W) -> (C,T,H,W)
            video = np.transpose(video, (1, 0, 2, 3))
        elif video.shape[0] in (1, 3):
            # already (C,T,H,W)
            pass
        else:
            raise ValueError(f"Unsupported video layout for shape {video.shape}")

        video_t = torch.from_numpy(np.ascontiguousarray(video)).float()
        if video_t.max() > 1.0:
            video_t = video_t / 255.0
        return video_t

#this handles ambiguous input size and outputs into the correct size for geometrical synchronization.
    def _to_landmark_tnd(self, landmarks: np.ndarray, expected_t: int, h: int, w: int) -> torch.Tensor:
        if landmarks.ndim == 2:
            landmarks = landmarks[None, ...]
        if landmarks.ndim != 3:
            raise ValueError(f"Expected landmarks with 3 dims, got shape {landmarks.shape}")

        # Handle either (T,N,D) or (N,T,D).
        if landmarks.shape[0] != expected_t and landmarks.shape[1] == expected_t:
            landmarks = np.transpose(landmarks, (1, 0, 2))

        lmk_t = torch.from_numpy(np.ascontiguousarray(landmarks)).float()
        if lmk_t.shape[-1] < 2:
            raise ValueError(f"Landmark dim must be >=2, got shape {lmk_t.shape}")

        # Convert pixel coordinates to normalized coordinates if needed.
        if lmk_t[..., 0].max() > 1.0 or lmk_t[..., 1].max() > 1.0:
            lmk_t[..., 0] = lmk_t[..., 0] / max(float(w - 1), 1.0)
            lmk_t[..., 1] = lmk_t[..., 1] / max(float(h - 1), 1.0)

        lmk_t[..., :2] = lmk_t[..., :2].clamp_(0.0, 1.0) #normalizing the pixels
        return lmk_t

    def _random_temporal_crop(
        self,
        video: torch.Tensor,
        landmarks: torch.Tensor,
        target_t: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Keep both streams aligned in time.
        total_t = min(video.shape[1], landmarks.shape[0])
        if total_t <= 0:
            raise ValueError("Temporal dimension is zero after loading video/landmarks")

        video = video[:, :total_t, :, :]
        landmarks = landmarks[:total_t, :, :]

        if total_t >= target_t:
            start = int(torch.randint(0, total_t - target_t + 1, (1,)).item())
            end = start + target_t
            return video[:, start:end, :, :], landmarks[start:end, :, :]

        # If sequence is shorter than target_t, pad by repeating last frame.
        pad_t = target_t - total_t
        video_pad = video[:, -1:, :, :].repeat(1, pad_t, 1, 1)
        landmarks_pad = landmarks[-1:, :, :].repeat(pad_t, 1, 1)
        video = torch.cat([video, video_pad], dim=1)
        landmarks = torch.cat([landmarks, landmarks_pad], dim=0)
        return video, landmarks


def collate_video_landmark_fn(batch: Iterable[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    videos = torch.stack([item["video"] for item in batch], dim=0)
    landmarks = torch.stack([item["landmarks"] for item in batch], dim=0)
    labels = torch.stack([item["label"] for item in batch], dim=0)
    return {
        "video": videos,
        "landmarks": landmarks,
        "label": labels,
    }
