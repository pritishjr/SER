"""Shared RAVDESS filename parsing and actor-based split policy."""

from __future__ import annotations

from pathlib import Path

EMOTION_MAP = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}


def parse_ravdess_filename(filename: str) -> tuple[str, int, int] | None:
    """Return (recording_id, label_id [0..7], actor_id) or None if not RAVDESS.

    recording_id drops the leading modality field (01/02/03) and any trailing
    augmentation suffix after '_', so matching audio and video clips share an ID.
    """
    base_stem = Path(filename).stem.split("_", 1)[0]
    parts = base_stem.split("-")
    if len(parts) != 7 or parts[2] not in EMOTION_MAP:
        return None
    try:
        label_id = int(parts[2]) - 1
        actor_id = int(parts[6])
    except ValueError:
        return None
    recording_id = "-".join(parts[1:])
    return recording_id, label_id, actor_id


def actor_split(actor_id: int) -> str:
    if actor_id <= 20:
        return "train"
    if actor_id <= 22:
        return "val"
    return "test"


def in_split(filename: str, split: str) -> bool:
    if split not in ("train", "val", "test", "all"):
        raise ValueError(f"split must be one of: train, val, test, all (got {split!r})")
    parsed = parse_ravdess_filename(filename)
    if parsed is None:
        return False
    if split == "all":
        return True
    return actor_split(parsed[2]) == split
