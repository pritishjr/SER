"""Offline exporter for augmented RAVDESS video .npy samples."""

from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.video_vivit_load import RAVDESSVideoDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export offline augmented video .npy files")
    parser.add_argument("--video_dir", type=str, default="data/processed/video", help="Source video .npy directory.")
    parser.add_argument("--output_root", type=str, default="data/processed/video_augmented_vivit", help="Output root.")
    parser.add_argument("--split", type=str, default="train", choices=["train", "val", "test", "all"])
    parser.add_argument("--clip_len", type=int, default=32, help="Temporal clip length.")
    parser.add_argument("--disable_augmentation", action="store_true", help="Disable geometric augmentations.")
    parser.add_argument("--force_augment", action="store_true", help="Apply augmentation even for non-train splits.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    output_root = Path(args.output_root)
    output_video_dir = output_root / "video"
    output_video_dir.mkdir(parents=True, exist_ok=True)

    dataset = RAVDESSVideoDataset(
        video_dir=args.video_dir,
        split=args.split,
        clip_len=args.clip_len,
        apply_augmentation=not args.disable_augmentation,
        oversample=(args.split == "train"),
    )

    name_counters = defaultdict(int)
    manifest_rows = []
    will_be_augmented = args.force_augment or (dataset.apply_augmentation and dataset.split == "train")

    for idx in tqdm(range(len(dataset)), desc="Exporting augmented samples"):
        sample = dataset[idx]
        base_idx = dataset.expanded_indices[idx]
        source_video_path = Path(dataset.samples[base_idx]["video_path"])
        source_stem = source_video_path.stem

        name_counters[source_stem] += 1
        out_name = f"{source_stem}_aug_{name_counters[source_stem]:03d}.npy" if will_be_augmented else f"{source_stem}.npy"

        video_t = sample["video"]
        if args.force_augment and not (dataset.apply_augmentation and dataset.split == "train"):
            video_t = dataset.augment(video_t)

        # Save in [0, 1] float32 to match existing processed video files on disk.
        video_np = ((video_t + 1.0) * 0.5).clamp(0.0, 1.0).cpu().numpy().astype(np.float32)
        out_video_path = output_video_dir / out_name
        np.save(out_video_path, video_np)

        manifest_rows.append(
            {
                "source_file": source_video_path.name,
                "aug_file": out_name,
                "video_aug_path": str(out_video_path),
                "label_id": int(sample["label"].item()),
            }
        )

    manifest_path = output_root / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["source_file", "aug_file", "video_aug_path", "label_id"])
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"Done. Exported {len(manifest_rows)} samples to {output_video_dir} (manifest: {manifest_path})")


if __name__ == "__main__":
    main()
