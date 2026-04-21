"""
Offline exporter for augmented video + landmark samples.

Writes augmented clips as .npy files by iterating over
RAVDESSVideoLandmarkDataset (which already performs oversampling,
random temporal crop, and synchronized augmentations).
"""

from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import torch
from tqdm import tqdm

try:
    from src.data.video_vivit_load import RAVDESSVideoLandmarkDataset
except ModuleNotFoundError:
    # Allow running this file directly: python src/data/export_video_landmark_augmented.py
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from src.data.video_vivit_load import RAVDESSVideoLandmarkDataset

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export offline augmented video and landmark .npy files"
    )
    parser.add_argument(
        "--video_dir",
        type=str,
        default="data/processed/video",
        help="Directory with source video .npy files.",
    )
    parser.add_argument(
        "--landmark_dir",
        type=str,
        default='./data/processed/landmarks',
        help="Directory with source landmark .npy files (same filenames as video files).",
    )
    parser.add_argument(
        "--output_root",
        type=str,
        default="data/processed/video_augmented_vivit",
        help="Root folder for augmented outputs.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train", #should be trainin only anyways
        choices=["train", "val", "test", "all"], 
        help="Dataset split used by actor-based filtering.",
    )
    parser.add_argument(
        "--clip_len",
        type=int,
        default=32,
        help="Temporal clip length after random crop.",
    )
    parser.add_argument(
        "--disable_augmentation",
        action="store_true",
        help="Disable stochastic geometric/jitter augmentations (temporal crop still applies).",
    )
    parser.add_argument(
        "--force_augment",
        action="store_true",
        help="Force geometric/jitter augmentations even for non-train splits (overrides --disable_augmentation).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed for reproducible augmentation export.",
    )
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
    output_landmark_dir = output_root / "landmarks"
    output_video_dir.mkdir(parents=True, exist_ok=True)
    output_landmark_dir.mkdir(parents=True, exist_ok=True)

    dataset = RAVDESSVideoLandmarkDataset( #in 
        video_dir=args.video_dir,
        landmark_dir=args.landmark_dir,
        split=args.split,
        clip_len=args.clip_len,
        apply_augmentation=not args.disable_augmentation,
    )

    name_counters = defaultdict(int)
    manifest_rows = []

    for idx in tqdm(range(len(dataset)), desc="Exporting augmented samples"):
        sample = dataset[idx]

        base_idx = dataset.expanded_indices[idx]
        source_video_path = Path(dataset.samples[base_idx]["video_path"])
        source_stem = source_video_path.stem

        # Decide whether this exported clip should be considered "augmented".
        will_be_augmented = args.force_augment or (
            dataset.apply_augmentation and getattr(dataset, "split", "train") == "train"
        )

        name_counters[source_stem] += 1
        aug_id = name_counters[source_stem]

        if will_be_augmented:
            out_name = f"{source_stem}_aug_{aug_id:03d}.npy"
        else:
            out_name = f"{source_stem}.npy"

        # If user requested forced augmentation on non-train splits, apply it here.
        if args.force_augment and not (dataset.apply_augmentation and getattr(dataset, "split", "train") == "train"):
            try:
                # sample["video"] and sample["landmarks"] are tensors; apply the dataset's augmentor
                video_t, lmk_t = dataset.augment(sample["video"], sample["landmarks"])
            except Exception:
                # Fallback to the original tensors if augment fails for any reason
                video_t = sample["video"]
                lmk_t = sample["landmarks"]
        else:
            video_t = sample["video"]
            lmk_t = sample["landmarks"]

        video_np = video_t.cpu().numpy().astype(np.float32)
        landmarks_np = lmk_t.cpu().numpy().astype(np.float32)
        label_id = int(sample["label"].item())

        out_video_path = output_video_dir / out_name
        out_landmark_path = output_landmark_dir / out_name

        np.save(out_video_path, video_np)
        np.save(out_landmark_path, landmarks_np)

        manifest_rows.append(
            {
                "source_file": source_video_path.name,
                "aug_file": out_name,
                "video_aug_path": str(out_video_path),
                "landmark_aug_path": str(out_landmark_path),
                "label_id": label_id,
            }
        )

    manifest_path = output_root / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "source_file",
                "aug_file",
                "video_aug_path",
                "landmark_aug_path",
                "label_id",
            ],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    print("Done.")
    print(f"Saved video npy files to: {output_video_dir}")
    print(f"Saved landmark npy files to: {output_landmark_dir}")
    print(f"Saved manifest to: {manifest_path}")
    print(f"Total exported samples: {len(manifest_rows)}")


if __name__ == "__main__":
    main()
