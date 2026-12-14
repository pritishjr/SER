"""Audio-only RAVDESS dataset loader for HuBERT fine-tuning and evaluation."""

from __future__ import annotations

import os

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from .ravdess import actor_split, in_split, parse_ravdess_filename


class AudioEmotionDataset(Dataset):
    def __init__(self, audio_dir: str, split: str = "train"):
        super().__init__()
        if split not in ("train", "val", "test"):
            raise ValueError("split must be one of: train, val, test")
        if not os.path.isdir(audio_dir):
            raise FileNotFoundError(f"Audio directory not found: {audio_dir}")

        self.audio_dir = audio_dir
        self.split = split
        self.filenames = sorted(
            f for f in os.listdir(audio_dir) if f.endswith(".npy") and in_split(f, split)
        )

        if not self.filenames:
            raise ValueError(f"No files found for split={split!r} in {audio_dir!r}")

    def __len__(self) -> int:
        return len(self.filenames)

    def __getitem__(self, idx: int) -> dict:
        filename = self.filenames[idx]
        audio_np = np.load(os.path.join(self.audio_dir, filename))
        waveform = torch.from_numpy(audio_np).float().flatten()
        # HuBERT expects zero-mean, unit-variance waveforms per utterance.
        waveform = (waveform - waveform.mean()) / waveform.std(unbiased=False).clamp_min(1e-6)

        label = torch.tensor(parse_label_from_filename(filename), dtype=torch.long)
        return {
            "audio": waveform,
            "label": label,
            "filename": filename,
        }


def parse_label_from_filename(filename: str) -> int:
    parsed = parse_ravdess_filename(filename)
    if parsed is None:
        raise ValueError(f"Unexpected filename format: {filename}")
    return parsed[1]


def split_by_actor_id(filenames: list[str]) -> tuple[list[str], list[str], list[str]]:
    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for fname in filenames:
        parsed = parse_ravdess_filename(fname)
        if parsed is not None:
            splits[actor_split(parsed[2])].append(fname)
    return splits["train"], splits["val"], splits["test"]


def collate_audio_fn(batch: list[dict]) -> dict:
    audios = [item["audio"] for item in batch]
    labels = torch.stack([item["label"] for item in batch])
    filenames = [item["filename"] for item in batch]

    padded_audios = pad_sequence(audios, batch_first=True, padding_value=0.0)
    attention_masks = torch.zeros((len(audios), padded_audios.shape[1]), dtype=torch.long)
    for i, audio in enumerate(audios):
        attention_masks[i, : audio.shape[0]] = 1

    return {
        "audio": padded_audios,
        "attention_mask": attention_masks,
        "label": labels,
        "filename": filenames,
    }
