#!/usr/bin/env python3
"""
Offline selective augmentation for the RAVDESS speech-audio dataset.

Modes:
1) Default: write original + nine augmented variants (10x total)
2) Neutral boost: extra variants for Neutral to reach 20x total
3) Balanced target: write exactly N files per emotion class
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Optional

import librosa
import numpy as np
import soundfile as sf
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.ravdess import parse_ravdess_filename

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
NEUTRAL_CODE = "01"
DEFAULT_MULTIPLIER = 10
NEUTRAL_MULTIPLIER = 20


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate offline selective augmentations for RAVDESS speech audio."
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        default="data/processed/audio(.wav) from av",
        help="Directory containing source .wav files (searched recursively).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/processed/audio-hubert",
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
        "--target_per_class",
        type=int,
        default=None,
        help="If set, write exactly this many files per emotion class (balanced mode).",
    )
    parser.add_argument(
        "--clean_output",
        action="store_true",
        help="Delete existing .wav files in output_dir before writing new files.",
    )
    parser.add_argument(
        "--target_sr",
        type=int,
        default=16000,
        help="Target sample rate in Hz when loading WAV files (HuBERT expects 16000).",
    )
    parser.add_argument(
        "--subtype",
        type=str,
        default="PCM_16",
        help="soundfile output subtype (e.g. PCM_16, FLOAT).",
    )
    return parser.parse_args()


def parse_emotion_code(filename: str) -> str:
    """Return 2-digit RAVDESS emotion code (01..08) or raise ValueError."""
    parsed = parse_ravdess_filename(filename)
    if parsed is None:
        raise ValueError(f"Invalid RAVDESS filename format: {filename}")
    return f"{parsed[1] + 1:02d}"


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
        "noise_var": Compose(
            [
                AddGaussianSNR(
                    min_snr_db=12.0,
                    max_snr_db=25.0,
                    p=1.0,
                )
            ]
        ),
        "volume_high": Compose([Gain(min_gain_db=3.0, max_gain_db=3.0, p=1.0)]),
        "volume_low": Compose([Gain(min_gain_db=-3.0, max_gain_db=-3.0, p=1.0)]),
        "gain_var": Compose([Gain(min_gain_db=-3.0, max_gain_db=3.0, p=1.0)]),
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


def generate_neutral_extras(
    audio: np.ndarray,
    sr: int,
    augmenters: Dict[str, Optional[Compose]],
    count: int,
) -> Dict[str, np.ndarray]:
    outputs: Dict[str, np.ndarray] = {}
    if count <= 0:
        return outputs

    for idx in range(count):
        choice = idx % 5
        if choice == 0:
            wave = augmenters["noise_var"](samples=audio, sample_rate=sr)
            name = f"extra_{idx + 1:02d}_noise"
        elif choice == 1:
            wave = augmenters["gain_var"](samples=audio, sample_rate=sr)
            name = f"extra_{idx + 1:02d}_volume"
        elif choice == 2:
            n_steps = float(np.random.uniform(-1.0, 1.0))
            wave = apply_pitch_shift(audio, sr, n_steps)
            name = f"extra_{idx + 1:02d}_micro_pitch"
        elif choice == 3:
            rate = float(np.random.uniform(0.9, 1.1))
            wave = apply_time_stretch(audio, rate)
            name = f"extra_{idx + 1:02d}_speed"
        else:
            rate = float(np.random.uniform(0.9, 1.1))
            stretched = apply_time_stretch(audio, rate)
            wave = augmenters["noise_var"](samples=stretched, sample_rate=sr)
            name = f"extra_{idx + 1:02d}_combo_noise"

        outputs[name] = sanitize_audio(wave)

    return outputs


def generate_random_augmentation(
    audio: np.ndarray,
    sr: int,
    emotion_code: str,
    augmenters: Dict[str, Optional[Compose]],
    rng: np.random.Generator,
) -> tuple[str, np.ndarray]:
    choice = int(rng.integers(0, 6))
    if choice == 0:
        wave = augmenters["noise_var"](samples=audio, sample_rate=sr)
        name = "noise"
    elif choice == 1:
        wave = augmenters["gain_var"](samples=audio, sample_rate=sr)
        name = "volume"
    elif choice == 2:
        direction = 1.0 if emotion_code in HIGH_AROUSAL else -1.0
        n_steps = float(rng.uniform(0.5, 2.5) * direction)
        wave = apply_pitch_shift(audio, sr, n_steps)
        name = "pitch"
    elif choice == 3:
        direction = 1.0 if emotion_code in HIGH_AROUSAL else -1.0
        rate = 1.0 + direction * float(rng.uniform(0.05, 0.2))
        wave = apply_time_stretch(audio, rate)
        name = "speed"
    elif choice == 4:
        if augmenters.get("reverb") is not None:
            wave = augmenters["reverb"](samples=audio, sample_rate=sr)
        else:
            wave = apply_subtle_echo(audio, sr)
        name = "reverb"
    else:
        direction = 1.0 if emotion_code in HIGH_AROUSAL else -1.0
        rate = 1.0 + direction * float(rng.uniform(0.05, 0.2))
        stretched = apply_time_stretch(audio, rate)
        wave = augmenters["noise_var"](samples=stretched, sample_rate=sr)
        name = "combo_noise"

    return name, sanitize_audio(wave)


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.clean_output:
        for wav_path in output_dir.rglob("*.wav"):
            wav_path.unlink()

    wav_files = sorted(
        path for path in input_dir.rglob("*") if path.is_file() and path.suffix.lower() == ".wav"
    )
    if not wav_files:
        raise FileNotFoundError(f"No .wav files found under: {input_dir}")

    augmenters = build_augmenters()
    files_processed = 0
    files_skipped = 0
    files_written = 0
    expected_total_files = 0

    if args.target_per_class is not None:
        if args.target_per_class <= 0:
            raise ValueError("target_per_class must be > 0")

        if not args.clean_output:
            existing = list(output_dir.rglob("*.wav"))
            if existing:
                print(
                    f"[warn] output_dir already has {len(existing)} wav files. "
                    "Counts may exceed target unless you use --clean_output or a new output_dir."
                )

        by_emotion: Dict[str, list[Path]] = {k: [] for k in EMOTION_LABELS.keys()}
        for wav_path in wav_files:
            try:
                code = parse_emotion_code(wav_path.name)
            except ValueError:
                files_skipped += 1
                continue
            by_emotion[code].append(wav_path)

        for emotion_code, files in by_emotion.items():
            if not files:
                print(f"[warn] No files for emotion {emotion_code}")
                continue

            target = args.target_per_class
            selected = list(files)
            if len(selected) > target:
                selected = list(rng.choice(selected, size=target, replace=False))
                print(
                    f"[warn] Emotion {emotion_code}: {len(files)} originals > target {target}; "
                    "subsampling originals."
                )

            remaining = max(0, target - len(selected))
            expected_total_files += target

            if not selected:
                continue

            base_per_source = 0
            extra = 0
            if remaining > 0:
                base_per_source = remaining // len(selected)
                extra = remaining % len(selected)

            for idx, wav_path in enumerate(selected):
                try:
                    audio, sr = librosa.load(wav_path, sr=args.target_sr, mono=True)
                except Exception as exc:
                    files_skipped += 1
                    print(f"[skip] {wav_path.name}: {exc}")
                    continue

                audio = sanitize_audio(audio)

                original_out = output_dir / wav_path.name
                if args.overwrite or not original_out.exists():
                    sf.write(original_out, audio, sr, subtype=args.subtype)
                    files_written += 1

                files_processed += 1

                per_source = base_per_source + (1 if idx < extra else 0)
                for aug_idx in range(per_source):
                    aug_name, aug_audio = generate_random_augmentation(
                        audio,
                        sr,
                        emotion_code,
                        augmenters,
                        rng,
                    )
                    out_path = output_dir / f"{wav_path.stem}_bal_{aug_idx + 1:03d}_{aug_name}.wav"
                    if args.overwrite or not out_path.exists():
                        sf.write(out_path, aug_audio, sr, subtype=args.subtype)
                        files_written += 1

        print("\nDone.")
        print(f"Processed files : {files_processed}")
        print(f"Skipped files   : {files_skipped}")
        print(f"Written files   : {files_written}")
        print(f"Expected max files at target: {expected_total_files}")
        return

    for wav_path in tqdm(wav_files, desc="Augmenting RAVDESS", unit="file"):
        try:
            emotion_code = parse_emotion_code(wav_path.name)
        except ValueError as exc:
            files_skipped += 1
            print(f"[skip] {wav_path.name}: {exc}")
            continue

        audio, sr = librosa.load(wav_path, sr=args.target_sr, mono=True)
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

        target_multiplier = NEUTRAL_MULTIPLIER if emotion_code == NEUTRAL_CODE else DEFAULT_MULTIPLIER
        extra_count = max(0, target_multiplier - DEFAULT_MULTIPLIER)
        if extra_count:
            extras = generate_neutral_extras(audio, sr, augmenters, extra_count)
            for aug_name, aug_audio in extras.items():
                out_path = output_dir / f"{wav_path.stem}_{aug_name}.wav"
                if args.overwrite or not out_path.exists():
                    sf.write(out_path, aug_audio, sr, subtype=args.subtype)
                    files_written += 1

        expected_total_files += target_multiplier

        files_processed += 1

    print("\nDone.")
    print(f"Processed files : {files_processed}")
    print(f"Skipped files   : {files_skipped}")
    print(f"Written files   : {files_written}")
    print(f"Expected max files at 10x/20x: {expected_total_files}")


if __name__ == "__main__":
    main()
