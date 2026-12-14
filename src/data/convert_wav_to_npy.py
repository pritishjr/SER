#!/usr/bin/env python3
"""
Convert a directory of `.wav` files to `.npy` waveforms.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert .wav files to .npy waveforms.")
    parser.add_argument(
        "--input_dir",
        type=str,
        default="data/processed/audio-hubert",
        help="Directory containing .wav files.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/processed/audio-hubert-npy",
        help="Directory to save .npy files.",
    )
    parser.add_argument(
        "--target_sr",
        type=int,
        default=16000,
        help="Target sample rate in Hz for HuBERT (resamples if input differs).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing .npy files.",
    )
    return parser.parse_args()


def sanitize_audio(audio: np.ndarray) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)
    audio = np.nan_to_num(audio, nan=0.0, posinf=1.0, neginf=-1.0)
    return np.clip(audio, -1.0, 1.0)


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    wav_files = sorted(input_dir.rglob("*.wav"))
    if not wav_files:
        raise FileNotFoundError(f"No .wav files found under: {input_dir}")

    converted = 0
    skipped = 0

    for wav_path in tqdm(wav_files, desc="Converting WAV -> NPY", unit="file"):
        rel_path = wav_path.relative_to(input_dir)
        out_path = (output_dir / rel_path).with_suffix(".npy")
        out_path.parent.mkdir(parents=True, exist_ok=True)

        if out_path.exists() and not args.overwrite:
            skipped += 1
            continue

        waveform, sr = sf.read(wav_path, always_2d=False)
        waveform = np.asarray(waveform, dtype=np.float32)
        if waveform.ndim == 2:
            waveform = np.mean(waveform, axis=1)
        if sr != args.target_sr:
            waveform = librosa.resample(waveform, orig_sr=sr, target_sr=args.target_sr)
        waveform = sanitize_audio(waveform)
        np.save(out_path, waveform.astype(np.float32))
        converted += 1

    print("\nDone.")
    print(f"Input WAV files : {len(wav_files)}")
    print(f"Converted NPY   : {converted}")
    print(f"Skipped existing: {skipped}")
    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()
