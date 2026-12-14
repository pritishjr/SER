"""Multimodal audio+video dataset paired by RAVDESS recording ID."""

from __future__ import annotations

import os
from collections import defaultdict

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from .ravdess import in_split, parse_ravdess_filename


def _normalize_waveform(waveform: torch.Tensor) -> torch.Tensor:
    # HuBERT expects zero-mean, unit-variance waveforms per utterance.
    mean = waveform.mean()
    std = waveform.std(unbiased=False).clamp_min(1e-6)
    return (waveform - mean) / std


def _normalize_video_cthw(video_np: np.ndarray) -> torch.Tensor:
    if video_np.ndim != 4:
        raise ValueError(f"Expected 4D video array, got shape {video_np.shape}")

    if video_np.shape[-1] in (1, 3):
        video_np = np.transpose(video_np, (3, 0, 1, 2))
    elif video_np.shape[1] in (1, 3):
        video_np = np.transpose(video_np, (1, 0, 2, 3))
    elif video_np.shape[0] not in (1, 3):
        raise ValueError(f"Unsupported video layout for shape {video_np.shape}")

    video_tensor = torch.from_numpy(np.ascontiguousarray(video_np)).float()
    if video_tensor.max() > 1.0:
        video_tensor = video_tensor / 255.0
    # ViViT expects pixels in [-1, 1]; convert [0, 1] inputs without double-shifting.
    if video_tensor.min() >= 0.0:
        video_tensor = video_tensor * 2.0 - 1.0
    return video_tensor


class MultimodalData(Dataset):
    def __init__(self, audio_dir: str, video_dir: str, split: str = "train"):
        super().__init__()
        if split not in ("train", "val", "test"):
            raise ValueError("Invalid split. Expected one of: train, val, test")

        self.audio_dir = audio_dir
        self.video_dir = video_dir
        self.split = split

        video_by_recording: dict[str, list[str]] = defaultdict(list)
        for fname in sorted(f for f in os.listdir(video_dir) if f.endswith(".npy")):
            if not in_split(fname, split):
                continue
            parsed = parse_ravdess_filename(fname)
            if parsed is not None:
                video_by_recording[parsed[0]].append(fname)

        self.video_by_recording = dict(video_by_recording)
        self.audio_filenames: list[str] = []
        self.recording_ids: list[str] = []
        self.labels: list[int] = []

        for fname in sorted(f for f in os.listdir(audio_dir) if f.endswith(".npy")):
            if not in_split(fname, split):
                continue
            parsed = parse_ravdess_filename(fname)
            if parsed is None:
                continue
            recording_id, label_id, _ = parsed
            if recording_id not in self.video_by_recording:
                continue
            self.audio_filenames.append(fname)
            self.recording_ids.append(recording_id)
            self.labels.append(label_id)

        if not self.audio_filenames:
            raise RuntimeError(
                f"No matching audio/video recording pairs found for split={split!r} "
                f"in audio_dir={audio_dir!r} and video_dir={video_dir!r}"
            )

        self.filenames = self.audio_filenames

    def __len__(self) -> int:
        return len(self.audio_filenames)

    def __getitem__(self, idx: int) -> dict:
        audio_filename = self.audio_filenames[idx]
        recording_id = self.recording_ids[idx]
        video_candidates = self.video_by_recording[recording_id]

        if self.split == "train" and len(video_candidates) > 1:
            video_filename = video_candidates[int(np.random.randint(len(video_candidates)))]
        else:
            video_filename = video_candidates[0]

        audio_np = np.load(os.path.join(self.audio_dir, audio_filename))
        video_np = np.load(os.path.join(self.video_dir, video_filename))

        audio_tensor = _normalize_waveform(torch.from_numpy(audio_np).float().flatten())
        video_tensor = _normalize_video_cthw(video_np)
        label = torch.tensor(self.labels[idx], dtype=torch.long)

        return {
            "audio": audio_tensor,
            "video": video_tensor,
            "label": label,
            "video_label": label,
            "filename": audio_filename,
            "video_filename": video_filename,
        }


def collate_fn(batch: list[dict]) -> dict:
    audios = [item["audio"] for item in batch]
    videos = [item["video"] for item in batch]
    labels = [item["label"] for item in batch]
    video_labels = [item.get("video_label") for item in batch]
    filenames = [item["filename"] for item in batch]
    video_filenames = [item.get("video_filename") for item in batch]

    padded_audios = pad_sequence(audios, batch_first=True, padding_value=0.0)
    attention_masks = torch.zeros((len(audios), padded_audios.shape[1]), dtype=torch.long)
    for i, audio in enumerate(audios):
        attention_masks[i, : audio.shape[0]] = 1

    stacked_videos = torch.stack(videos)
    stacked_labels = torch.stack(labels)
    stacked_video_labels = torch.stack(video_labels) if all(lbl is not None for lbl in video_labels) else None

    return {
        "audio": padded_audios,
        "attention_mask": attention_masks,
        "video": stacked_videos,
        "label": stacked_labels,
        "video_label": stacked_video_labels,
        "filename": filenames,
        "video_filename": video_filenames,
    }


def main() -> None:
    print("--- Running Dataset Sanity Check ---")
    test_audio_dir = "./data/processed/audio-hubert-npy"
    test_video_dir = "./data/processed/video_augmented_vivit/video"

    test_dataset = MultimodalData(audio_dir=test_audio_dir, video_dir=test_video_dir, split="train")
    print(f"Successfully loaded {len(test_dataset)} paired files.")
    test_loader = DataLoader(test_dataset, batch_size=4, shuffle=True, collate_fn=collate_fn)
    for batch in test_loader:
        print(f"Audio Tensor: {batch['audio'].shape}")
        print(f"Attention Mask: {batch['attention_mask'].shape}")
        print(f"Video Tensor: {batch['video'].shape}")
        print(f"Labels: {batch['label'].shape}")
        break


if __name__ == "__main__":
    main()
