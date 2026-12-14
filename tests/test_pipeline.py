"""Unit tests for RAVDESS parsing, actor splits, pairing, normalization, and masking."""

from __future__ import annotations

import csv
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.ravdess import actor_split, in_split, parse_ravdess_filename

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None


class TestRAVDESSParsing(unittest.TestCase):
    def test_parses_raw_and_augmented_filenames(self):
        raw = parse_ravdess_filename("01-01-03-01-02-02-19.npy")
        aug_audio = parse_ravdess_filename("03-01-03-01-02-02-19_pitch_light.npy")
        aug_video = parse_ravdess_filename("01-01-03-01-02-02-19_aug_001.npy")

        self.assertEqual(raw, ("01-03-01-02-02-19", 2, 19))
        # Modality prefix and augmentation suffixes map to the same recording ID.
        self.assertEqual(aug_audio, raw)
        self.assertEqual(aug_video, raw)
        self.assertIsNone(parse_ravdess_filename("not_ravdess.npy"))
        self.assertIsNone(parse_ravdess_filename("01-01-99-01-01-01-01.npy"))

    def test_actor_splits_are_disjoint(self):
        for actor in range(1, 25):
            fname = f"01-01-01-01-01-01-{actor:02d}_aug_001.npy"
            matches = [s for s in ("train", "val", "test") if in_split(fname, s)]
            self.assertEqual(len(matches), 1)
            self.assertEqual(matches[0], actor_split(actor))
            self.assertTrue(in_split(fname, "all"))


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "requires torch and numpy")
class TestDatasetsAndMask(unittest.TestCase):
    def test_multimodal_pairs_by_recording_id_and_normalizes(self):
        import numpy as np
        from src.data.load_dataset import MultimodalData

        with tempfile.TemporaryDirectory() as tmp:
            audio_dir = Path(tmp) / "audio"
            video_dir = Path(tmp) / "video"
            audio_dir.mkdir()
            video_dir.mkdir()

            # Two different emotions for actor 21 (val) + one train actor 01.
            clips = [
                ("01-01-03-01-01-01-21.npy", "01-01-03-01-01-01-21.npy"),
                ("01-01-05-01-01-01-21.npy", "01-01-05-01-01-01-21.npy"),
                ("01-01-01-01-01-01-01_pitch.npy", "01-01-01-01-01-01-01_aug_001.npy"),
            ]
            for a_name, v_name in clips:
                np.save(audio_dir / a_name, np.linspace(-0.5, 0.5, 160, dtype=np.float32))
                np.save(video_dir / v_name, np.full((32, 8, 8, 3), 255, dtype=np.uint8))

            val_ds = MultimodalData(str(audio_dir), str(video_dir), split="val")
            self.assertEqual(len(val_ds), 2)
            for idx in range(len(val_ds)):
                item = val_ds[idx]
                a_id = parse_ravdess_filename(item["filename"])[0]
                v_id = parse_ravdess_filename(item["video_filename"])[0]
                self.assertEqual(a_id, v_id)
                self.assertAlmostEqual(float(item["audio"].mean()), 0.0, places=5)
                self.assertAlmostEqual(float(item["video"].max()), 1.0, places=5)
                self.assertAlmostEqual(float(item["video"].min()), 1.0, places=5)

    def test_audio_dataset_needs_only_its_own_dir(self):
        import numpy as np
        from src.data.audio_load import AudioEmotionDataset

        with tempfile.TemporaryDirectory() as tmp:
            np.save(Path(tmp) / "01-01-04-01-01-01-05_noise.npy", np.linspace(-1, 1, 100, dtype=np.float32))
            ds = AudioEmotionDataset(audio_dir=tmp, split="train")
            self.assertEqual(len(ds), 1)
            self.assertEqual(int(ds[0]["label"]), 3)

    def test_video_dataset_does_not_oversample_by_default_and_scales_to_minus1_1(self):
        import numpy as np
        from src.data.video_vivit_load import RAVDESSVideoDataset

        with tempfile.TemporaryDirectory() as tmp:
            np.save(Path(tmp) / "01-01-01-01-01-01-02_aug_001.npy", np.zeros((32, 8, 8, 3), dtype=np.uint8))
            ds = RAVDESSVideoDataset(video_dir=tmp, split="train")
            self.assertEqual(len(ds), 1)
            item = ds[0]
            self.assertEqual(tuple(item["video"].shape), (3, 32, 8, 8))
            self.assertAlmostEqual(float(item["video"].min()), -1.0, places=5)

    def test_wo_mask_preserved_on_load(self):
        import torch
        from src.models.fusion_model import WOMaskedClassifier

        clf = WOMaskedClassifier(input_dim=8, num_classes=4, hidden_dims=(4,))
        clf.wo_mask.copy_(torch.tensor([1, 0, 1, 0, 1, 0, 1, 0], dtype=torch.float32))
        state = clf.state_dict()

        reloaded = WOMaskedClassifier(input_dim=8, num_classes=4, hidden_dims=(4,))
        reloaded.load_state_dict(state, strict=True)
        self.assertEqual(int(reloaded.wo_mask.sum().item()), 4)


@unittest.skipUnless(HAS_NUMPY and HAS_SKLEARN, "requires numpy and scikit-learn")
class TestWalrusActorGrouping(unittest.TestCase):
    def test_load_actor_groups_reads_metadata(self):
        import numpy as np
        from src.features.walrus import load_actor_groups

        with tempfile.TemporaryDirectory() as tmp:
            meta = Path(tmp) / "train_metadata.csv"
            with meta.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=["index", "audio_filename", "video_filename", "label"])
                writer.writeheader()
                for idx, actor in enumerate([1, 1, 2, 2, 3, 3]):
                    writer.writerow(
                        {
                            "index": idx,
                            "audio_filename": f"01-01-01-01-01-01-{actor:02d}_aug.npy",
                            "video_filename": f"01-01-01-01-01-01-{actor:02d}.npy",
                            "label": 0,
                        }
                    )
            groups = load_actor_groups(meta, expected_count=6)
            self.assertIsNotNone(groups)
            self.assertEqual(groups.tolist(), [1, 1, 2, 2, 3, 3])


if __name__ == "__main__":
    unittest.main()
