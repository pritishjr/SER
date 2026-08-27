#!/usr/bin/env python3
"""Extract pooled fusion embeddings from a trained multimodal checkpoint.

This utility loads a trained :class:`~src.models.fusion_model.FusionModel`,
runs one or more actor-based dataset splits through it in inference mode, and
stores the resulting 1536-dimensional fusion embeddings alongside labels and
sample metadata.

The current dataset samples a random video clip from the same split for each
audio sample, so the extracted embeddings are tied to the exact pairing chosen
by the dataloader. Use ``--seed`` to keep that pairing reproducible.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from functools import partial
from pathlib import Path
from typing import Sequence

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import DEVICE
from src.data.load_dataset import MultimodalData, collate_fn
from src.models.fusion_model import FusionModel

DEFAULT_AUDIO_DIR = "./data/processed/audio-hubert-npy"
DEFAULT_VIDEO_DIR = "./data/processed/video_augmented_vivit/video"
DEFAULT_VAL_AUDIO_DIR = "./data/processed/audio-npy"
DEFAULT_VAL_VIDEO_DIR = "./data/processed/val_vivit_npy/video"
DEFAULT_TEST_AUDIO_DIR = "./data/processed/audio-test"
DEFAULT_TEST_VIDEO_DIR = "./data/processed/test_vivit_npy/video"
DEFAULT_CHECKPOINT_PATH = "./models/base_model.pth"
DEFAULT_OUTPUT_DIR = "./data/interim/fusion_embeddings"
DEFAULT_BATCH_SIZE = 10
DEFAULT_SEED = 42
DEFAULT_SPLITS = ("train", "val")
NUM_CLASSES = 8
EMBEDDING_DIM = 1536


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract pooled fusion embeddings from a trained multimodal checkpoint.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint-path",
        "--model-path",
        dest="checkpoint_path",
        type=str,
        default=DEFAULT_CHECKPOINT_PATH,
        help="Path to a FusionModel checkpoint. Structured checkpoints with model_state_dict are supported.",
    )
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        dest="output_dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where embeddings, labels, and metadata will be written.",
    )
    parser.add_argument(
        "--audio-dir",
        "--audio_dir",
        dest="audio_dir",
        type=str,
        default=None,
        help="Optional shared audio directory for all requested splits unless split-specific overrides are set.",
    )
    parser.add_argument(
        "--video-dir",
        "--video_dir",
        dest="video_dir",
        type=str,
        default=None,
        help="Optional shared video directory for all requested splits unless split-specific overrides are set.",
    )
    parser.add_argument(
        "--train-audio-dir",
        dest="train_audio_dir",
        type=str,
        default=None,
        help="Optional audio directory override for the train split.",
    )
    parser.add_argument(
        "--train-video-dir",
        dest="train_video_dir",
        type=str,
        default=None,
        help="Optional video directory override for the train split.",
    )
    parser.add_argument(
        "--val-audio-dir",
        dest="val_audio_dir",
        type=str,
        default=None,
        help="Optional audio directory override for the val split.",
    )
    parser.add_argument(
        "--val-video-dir",
        dest="val_video_dir",
        type=str,
        default=None,
        help="Optional video directory override for the val split.",
    )
    parser.add_argument(
        "--test-audio-dir",
        dest="test_audio_dir",
        type=str,
        default=None,
        help="Optional audio directory override for the test split.",
    )
    parser.add_argument(
        "--test-video-dir",
        dest="test_video_dir",
        type=str,
        default=None,
        help="Optional video directory override for the test split.",
    )
    parser.add_argument(
        "--splits",
        "--split",
        dest="splits",
        nargs="+",
        choices=("train", "val", "test"),
        default=list(DEFAULT_SPLITS),
        help="One or more dataset splits to extract.",
    )
    parser.add_argument(
        "--batch-size",
        "--batch_size",
        dest="batch_size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Extraction batch size.",
    )
    parser.add_argument(
        "--num-workers",
        "--num_workers",
        dest="num_workers",
        type=int,
        default=0,
        help="Number of DataLoader workers.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed used for reproducible audio/video pairing.",
    )
    parser.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable deterministic PyTorch flags where practical.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Optional device override such as cpu, cuda, or cuda:0. Defaults to config.DEVICE.",
    )
    return parser.parse_args(argv)


def _resolve_split_dirs(args: argparse.Namespace, split: str) -> tuple[str, str]:
    if split not in ("train", "val", "test"):
        raise ValueError(f"Unsupported split: {split}")

    split_audio_default = {
        "train": DEFAULT_AUDIO_DIR,
        "val": DEFAULT_VAL_AUDIO_DIR,
        "test": DEFAULT_TEST_AUDIO_DIR,
    }[split]
    split_video_default = {
        "train": DEFAULT_VIDEO_DIR,
        "val": DEFAULT_VAL_VIDEO_DIR,
        "test": DEFAULT_TEST_VIDEO_DIR,
    }[split]

    split_audio_override = getattr(args, f"{split}_audio_dir")
    split_video_override = getattr(args, f"{split}_video_dir")

    audio_dir = split_audio_override or args.audio_dir or split_audio_default
    video_dir = split_video_override or args.video_dir or split_video_default
    return audio_dir, video_dir


def _validate_args(args: argparse.Namespace) -> None:
    if args.batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {args.batch_size}")
    if args.num_workers < 0:
        raise ValueError(f"num_workers must be >= 0, got {args.num_workers}")
    if (args.audio_dir is None) != (args.video_dir is None):
        raise ValueError("Provide both --audio-dir and --video-dir together when using shared directories.")

    checkpoint_path = Path(args.checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint path not found: {checkpoint_path}")

    for split in args.splits:
        audio_root, video_root = _resolve_split_dirs(args, split)
        split_audio_dir = Path(audio_root)
        split_video_dir = Path(video_root)

        if not split_audio_dir.is_dir():
            raise FileNotFoundError(f"Audio directory for {split} split not found: {split_audio_dir}")
        if not any(split_audio_dir.glob("*.npy")):
            raise RuntimeError(f"No .npy files found in audio directory for {split} split: {split_audio_dir}")

        if not split_video_dir.is_dir():
            raise FileNotFoundError(f"Video directory for {split} split not found: {split_video_dir}")
        if not any(split_video_dir.glob("*.npy")):
            raise RuntimeError(f"No .npy files found in video directory for {split} split: {split_video_dir}")


def _set_seed(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _resolve_device(device_override: str | None) -> torch.device:
    return torch.device(device_override) if device_override else DEVICE


def _seed_worker(worker_id: int, seed: int) -> None:
    worker_seed = seed + worker_id
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)


def _build_loader(dataset: MultimodalData, batch_size: int, num_workers: int, seed: int, device: torch.device) -> DataLoader:
    pin_memory = device.type == "cuda"
    worker_init_fn = partial(_seed_worker, seed=seed) if num_workers > 0 else None
    generator = torch.Generator().manual_seed(seed) if num_workers > 0 else None

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
        worker_init_fn=worker_init_fn,
        generator=generator,
    )


def _load_model(checkpoint_path: Path, device: torch.device) -> FusionModel:
    print(f"Loading checkpoint from {checkpoint_path}...")

    model = FusionModel(num_classes=NUM_CLASSES)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        loaded_epoch = int(checkpoint.get("epoch", 0))
        best_val_accuracy = float(checkpoint.get("best_val_accuracy", checkpoint.get("val_accuracy", float("nan"))))
        print(
            f"Loaded structured checkpoint (epoch={loaded_epoch}, best_val_accuracy={best_val_accuracy:.4f})."
        )
    elif isinstance(checkpoint, dict):
        state_dict = checkpoint
        print("Loaded raw state_dict checkpoint.")
    else:
        raise TypeError(
            f"Unsupported checkpoint format in {checkpoint_path}. Expected a dict with model_state_dict or a raw state_dict dict."
        )

    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model


def _save_manifest(
    output_dir: Path,
    checkpoint_path: Path,
    device: torch.device,
    args: argparse.Namespace,
    resolved_split_dirs: dict[str, tuple[str, str]],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "extraction_manifest.json"
    payload = {
        "checkpoint_path": str(checkpoint_path),
        "device": str(device),
        "seed": int(args.seed),
        "deterministic": bool(args.deterministic),
        "batch_size": int(args.batch_size),
        "num_workers": int(args.num_workers),
        "splits": list(args.splits),
        "split_directories": {
            split: {"audio_dir": dirs[0], "video_dir": dirs[1]}
            for split, dirs in resolved_split_dirs.items()
        },
    }
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved extraction manifest: {manifest_path}")


@torch.inference_mode()
def _extract_split_embeddings(
    model: FusionModel,
    loader: DataLoader,
    split: str,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    embedding_batches: list[np.ndarray] = []
    label_batches: list[np.ndarray] = []
    audio_filenames: list[str] = []
    video_filenames: list[str] = []

    for batch in tqdm(loader, desc=f"Extracting {split}", leave=False):
        audio = batch["audio"].to(device, non_blocking=True)
        video = batch["video"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["label"].cpu().numpy()

        embeddings = model(
            audio,
            video,
            audio_attention_mask=attention_mask,
            return_embeddings=True,
        )

        embedding_batches.append(embeddings.cpu().numpy())
        label_batches.append(labels)
        audio_filenames.extend(batch["filename"])
        video_filenames.extend(batch["video_filename"])

    if not embedding_batches:
        raise RuntimeError(f"No batches were produced for split '{split}'.")

    embeddings = np.concatenate(embedding_batches, axis=0)
    labels = np.concatenate(label_batches, axis=0)
    if embeddings.ndim != 2 or embeddings.shape[1] != EMBEDDING_DIM:
        raise RuntimeError(
            f"Unexpected embedding shape for split '{split}': expected (N, {EMBEDDING_DIM}), got {embeddings.shape}"
        )
    if labels.ndim != 1:
        raise RuntimeError(f"Unexpected label shape for split '{split}': got {labels.shape}")
    if np.any(labels < 0) or np.any(labels >= NUM_CLASSES):
        raise RuntimeError(f"Labels out of range [0, {NUM_CLASSES - 1}] detected in split '{split}'.")

    if not (len(audio_filenames) == len(video_filenames) == embeddings.shape[0] == labels.shape[0]):
        raise RuntimeError(
            f"Metadata mismatch for split '{split}': embeddings={embeddings.shape[0]}, labels={labels.shape[0]}, "
            f"audio_files={len(audio_filenames)}, video_files={len(video_filenames)}"
        )

    return embeddings, labels, audio_filenames, video_filenames


def _save_split_artifacts(
    output_dir: Path,
    split: str,
    embeddings: np.ndarray,
    labels: np.ndarray,
    audio_filenames: list[str],
    video_filenames: list[str],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    embeddings_path = output_dir / f"{split}_embeddings.npy"
    labels_path = output_dir / f"{split}_labels.npy"
    metadata_path = output_dir / f"{split}_metadata.csv"

    np.save(embeddings_path, np.asarray(embeddings, dtype=np.float32))
    np.save(labels_path, np.asarray(labels, dtype=np.int64))

    with metadata_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("index", "audio_filename", "video_filename", "label"),
        )
        writer.writeheader()
        for index, (audio_filename, video_filename, label) in enumerate(
            zip(audio_filenames, video_filenames, labels.tolist())
        ):
            writer.writerow(
                {
                    "index": index,
                    "audio_filename": audio_filename,
                    "video_filename": video_filename,
                    "label": int(label),
                }
            )

    print(
        f"[{split}] saved embeddings={embeddings_path.name} shape={embeddings.shape}, "
        f"labels={labels_path.name}, metadata={metadata_path.name}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    args.splits = list(dict.fromkeys(args.splits))
    _validate_args(args)
    _set_seed(args.seed, deterministic=args.deterministic)

    device = _resolve_device(args.device)
    print(f"Using device: {device}")
    print(f"Extracting splits: {', '.join(args.splits)}")

    model = _load_model(Path(args.checkpoint_path), device)
    output_dir = Path(args.output_dir)
    resolved_split_dirs = {split: _resolve_split_dirs(args, split) for split in args.splits}
    _save_manifest(
        output_dir=output_dir,
        checkpoint_path=Path(args.checkpoint_path),
        device=device,
        args=args,
        resolved_split_dirs=resolved_split_dirs,
    )

    for split in args.splits:
        print(f"Preparing {split} dataset...")
        split_audio_dir, split_video_dir = resolved_split_dirs[split]
        print(f"  audio_dir={split_audio_dir}")
        print(f"  video_dir={split_video_dir}")
        dataset = MultimodalData(audio_dir=split_audio_dir, video_dir=split_video_dir, split=split)
        if len(dataset) == 0:
            raise RuntimeError(
                f"Dataset split '{split}' is empty for audio_dir={split_audio_dir} and video_dir={split_video_dir}."
            )

        loader = _build_loader(dataset, args.batch_size, args.num_workers, args.seed, device)
        embeddings, labels, audio_filenames, video_filenames = _extract_split_embeddings(
            model=model,
            loader=loader,
            split=split,
            device=device,
        )
        _save_split_artifacts(
            output_dir=output_dir,
            split=split,
            embeddings=embeddings,
            labels=labels,
            audio_filenames=audio_filenames,
            video_filenames=video_filenames,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
