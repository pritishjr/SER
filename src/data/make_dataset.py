"""Scan raw RAVDESS audio/video files and export metadata.csv."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.ravdess import EMOTION_MAP, parse_ravdess_filename


def parsing_labels(sample_path: Path) -> dict | None:
    parsed = parse_ravdess_filename(sample_path.name)
    if parsed is None:
        return None
    parts = sample_path.stem.split("_", 1)[0].split("-")
    return {
        "Modality": "Audio" if parts[0] == "03" else "Video",
        "Emotion": EMOTION_MAP[parts[2]],
        "Emotional Intensity": "Normal" if parts[3] == "01" else "Strong",
        "Statements": "Kids are talking by the door" if parts[4] == "01" else "Dogs are sitting by the door",
        "Actor": parsed[2],
        "Sample_path": str(sample_path),
    }


def main(input_dir: str, output_file: str) -> None:
    raw_path = Path(input_dir)
    interim_data = []

    print("Crawling for audio and video files...")
    for ext in ("*.wav", "*.mp4"):
        for sample in sorted(raw_path.rglob(ext)):
            meta = parsing_labels(sample)
            if meta:
                interim_data.append(meta)

    out_path = Path(output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(interim_data).to_csv(out_path, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export interim RAVDESS metadata CSV.")
    parser.add_argument("--input", type=str, default="data/raw", help="Path to raw input directory.")
    parser.add_argument("--output", type=str, default="data/interim/metadata.csv", help="Output metadata CSV path.")
    args = parser.parse_args()
    main(args.input, args.output)
    print("DATASET CREATED.")
