#!/usr/bin/env python3
"""
Offline selective augmentation for the RAVDESS speech-audio dataset.

For each input `.wav` file, this script writes:
1. The original waveform (copied to output dir)
2. Nine augmented variants:
   - pitch_light
   - pitch_heavy
   - speed
   - volume
   - noise
   - reverb
   - micro_pitch
   - combo_1 (speed + noise)
   - combo_2 (pitch_light + reverb)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Optional

import librosa
import numpy as np
import soundfile as sf
from tqdm import tqdm

try:
    from audiomentations import AddGaussianSNR, Compose, Gain
except ImportError as exc:
    raise ImportError(
        "audiomentations is required. Install it with: pip install audiomentations"
    ) from exc

try:
    from audiomentations import RoomSimulator
except ImportError:
    RoomSimulator = None


EMOTION_LABELS = {
    "01": "Neutral",
    "02": "Calm",
    "03": "Happy",
    "04": "Sad",
    "05": "Angry",
    "06": "Fear",
    "07": "Disgust",
    "08": "Surprise",
}

HIGH_AROUSAL = {"03", "05", "06", "08"}
LOW_AROUSAL = {"01", "02", "04", "07"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate offline selective augmentations for RAVDESS speech audio."
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        default="data/raw/RAVDESS-speech-audio",
        help="Directory containing source .wav files (searched recursively).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/processed/augmented-audio",
        help="Directory to write originals + augmented .wav files.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for stochastic augmentations.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite files if they already exist in output_dir.",
    )
    parser.add_argument(
        "--subtype",
        type=str,
        default="PCM_16",
        help="soundfile output subtype (e.g. PCM_16, FLOAT).",
    )
    return parser.parse_args()


def parse_emotion_code(filename: str) -> str:
    """
    RAVDESS format: xx-xx-EE-xx-xx-xx-xx.wav
    Emotion is the 3rd dash-separated identifier (EE).
    """
    stem = Path(filename).stem
    parts = stem.split("-")
    if len(parts) != 7:
        raise ValueError(f"Invalid RAVDESS filename format: {filename}")
    emotion_code = parts[2]
    if emotion_code not in EMOTION_LABELS:
        raise ValueError(f"Unknown emotion code '{emotion_code}' in {filename}")
    return emotion_code


def sanitize_audio(audio: np.ndarray) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)
    audio = np.nan_to_num(audio, nan=0.0, posinf=1.0, neginf=-1.0)
    return np.clip(audio, -1.0, 1.0)


def apply_pitch_shift(audio: np.ndarray, sr: int, n_steps: float) -> np.ndarray:
    return librosa.effects.pitch_shift(audio, sr=sr, n_steps=n_steps)


def apply_time_stretch(audio: np.ndarray, rate: float) -> np.ndarray:
    return librosa.effects.time_stretch(audio, rate=rate)


def apply_subtle_echo(audio: np.ndarray, sr: int) -> np.ndarray:
    """
    Lightweight room-like echo/reverb using a short synthetic impulse response.
    """
    delay_samples = max(1, int(0.028 * sr))  # ~28 ms
    ir = np.zeros(delay_samples * 3 + 1, dtype=np.float32)
    ir[0] = 1.0
    ir[delay_samples] = 0.35
    ir[delay_samples * 2] = 0.20
    ir[delay_samples * 3] = 0.10

    reverbed = np.convolve(audio, ir, mode="full")[: len(audio)]
    peak = np.max(np.abs(reverbed))
    if peak > 1.0:
        reverbed = reverbed / peak
    return reverbed.astype(np.float32)


def build_augmenters() -> Dict[str, Optional[Compose]]:
    reverb_aug: Optional[Compose] = None
    if RoomSimulator is not None:
        try:
            reverb_aug = Compose([RoomSimulator(p=1.0)])
        except Exception:
            reverb_aug = None

    return {
        "noise": Compose(
            [
                AddGaussianSNR(
                    min_snr_db=15.0,
                    max_snr_db=15.0,
                    p=1.0,
                )
            ]
        ),
        "volume_high": Compose([Gain(min_gain_db=3.0, max_gain_db=3.0, p=1.0)]),
        "volume_low": Compose([Gain(min_gain_db=-3.0, max_gain_db=-3.0, p=1.0)]),
        "reverb": reverb_aug,
    }


def generate_augmentations(
    audio: np.ndarray,
    sr: int,
    emotion_code: str,
    augmenters: Dict[str, Optional[Compose]],
) -> Dict[str, np.ndarray]:
    is_high = emotion_code in HIGH_AROUSAL
    if emotion_code not in HIGH_AROUSAL and emotion_code not in LOW_AROUSAL:
        raise ValueError(f"Emotion code {emotion_code} is not assigned to any arousal group.")

    pitch_light_steps = 1.5 if is_high else -1.5
    pitch_heavy_steps = 2.5 if is_high else -2.5
    speed_rate = 1.15 if is_high else 0.85
    volume_aug = augmenters["volume_high"] if is_high else augmenters["volume_low"]

    pitch_light = apply_pitch_shift(audio, sr, pitch_light_steps)
    speed = apply_time_stretch(audio, speed_rate)

    reverb_aug = augmenters.get("reverb")

    if reverb_aug is not None:
        reverb = reverb_aug(samples=audio, sample_rate=sr)
        combo_2_reverb = reverb_aug(samples=pitch_light, sample_rate=sr)
    else:
        reverb = apply_subtle_echo(audio, sr)
        combo_2_reverb = apply_subtle_echo(pitch_light, sr)

    outputs = {
        "pitch_light": pitch_light,
        "pitch_heavy": apply_pitch_shift(audio, sr, pitch_heavy_steps),
        "speed": speed,
        "volume": volume_aug(samples=audio, sample_rate=sr),
        "noise": augmenters["noise"](samples=audio, sample_rate=sr),
        "reverb": reverb,
        "micro_pitch": apply_pitch_shift(audio, sr, 0.5),
        "combo_1": augmenters["noise"](samples=speed, sample_rate=sr),
        "combo_2": combo_2_reverb,
    }

    return {name: sanitize_audio(wave) for name, wave in outputs.items()}


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    wav_files = sorted(
        path for path in input_dir.rglob("*") if path.is_file() and path.suffix.lower() == ".wav"
    )
    if not wav_files:
        raise FileNotFoundError(f"No .wav files found under: {input_dir}")

    augmenters = build_augmenters()
    files_processed = 0
    files_skipped = 0
    files_written = 0

    for wav_path in tqdm(wav_files, desc="Augmenting RAVDESS", unit="file"):
        try:
            emotion_code = parse_emotion_code(wav_path.name)
        except ValueError as exc:
            files_skipped += 1
            print(f"[skip] {wav_path.name}: {exc}")
            continue

        audio, sr = librosa.load(wav_path, sr=None, mono=True)
        audio = sanitize_audio(audio)

        original_out = output_dir / wav_path.name
        if args.overwrite or not original_out.exists():
            sf.write(original_out, audio, sr, subtype=args.subtype)
            files_written += 1

        augmented = generate_augmentations(audio, sr, emotion_code, augmenters)
        for aug_name, aug_audio in augmented.items():
            out_path = output_dir / f"{wav_path.stem}_{aug_name}.wav"
            if args.overwrite or not out_path.exists():
                sf.write(out_path, aug_audio, sr, subtype=args.subtype)
                files_written += 1

        files_processed += 1

    print("\nDone.")
    print(f"Processed files : {files_processed}")
    print(f"Skipped files   : {files_skipped}")
    print(f"Written files   : {files_written}")
    print(f"Expected max new files at 10x: {files_processed * 10}")


if __name__ == "__main__":
    main()
