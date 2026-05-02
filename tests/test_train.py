import argparse

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.optim as optim

import train


class DummyFusionModel(nn.Module):
    def __init__(self, num_classes: int = 4) -> None:
        super().__init__()
        self.classifier = nn.Linear(1, num_classes)

    def forward(self, audio, video, audio_attention_mask=None, debug=False):
        pooled = audio.mean(dim=1, keepdim=True)
        return self.classifier(pooled)


def _make_args(**overrides):
    defaults = dict(
        epochs=1,
        batch_size=2,
        lr=1e-4,
        accum_steps=1,
        max_grad_norm=1.0,
        num_workers=0,
        freeze_audio_layers=0,
        freeze_video_layers=0,
        debug=False,
        debug_batches=1,
        log_every=1,
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def _make_batch(batch_size=2, num_classes=4):
    audio = torch.randn(batch_size, 6)
    video = torch.randn(batch_size, 4, 3, 2, 2)
    attention_mask = torch.ones(batch_size, 6, dtype=torch.long)
    labels = torch.randint(0, num_classes, (batch_size,))
    return {
        "audio": audio,
        "video": video,
        "attention_mask": attention_mask,
        "label": labels,
    }


@pytest.fixture(autouse=True)
def _force_cpu_device(monkeypatch):
    monkeypatch.setattr(train, "DEVICE", torch.device("cpu"), raising=False)


def test_validate_args_rejects_invalid_values():
    args = _make_args(epochs=0)
    with pytest.raises(ValueError):
        train.validate_args(args)

    args = _make_args(num_workers=-1)
    with pytest.raises(ValueError):
        train.validate_args(args)


def test_extract_label_from_filename():
    assert train._extract_label_from_filename("01-02-03-04-05-06-07.npy") == 2
    assert train._extract_label_from_filename("bad-name.npy") is None


def test_validate_data_dirs(tmp_path):
    audio_dir = tmp_path / "audio"
    video_dir = tmp_path / "video"
    audio_dir.mkdir()
    video_dir.mkdir()

    np.save(audio_dir / "01-01-01-01-01-01-01.npy", np.zeros((4,), dtype=np.float32))
    np.save(video_dir / "01-01-01-01-01-01-01.npy", np.zeros((2, 2, 2, 1), dtype=np.float32))

    train._validate_data_dirs(str(audio_dir), str(video_dir))


def test_validate_data_dirs_missing_files(tmp_path):
    audio_dir = tmp_path / "audio"
    video_dir = tmp_path / "video"
    audio_dir.mkdir()
    video_dir.mkdir()

    with pytest.raises(RuntimeError):
        train._validate_data_dirs(str(audio_dir), str(video_dir))


def test_to_device_batch_validates_shape():
    batch = _make_batch(batch_size=2, num_classes=4)
    audio, video, attention_mask, labels = train._to_device_batch(batch)

    assert audio.shape == (2, 6)
    assert video.shape == (2, 4, 3, 2, 2)
    assert attention_mask.shape == (2, 6)
    assert labels.shape == (2,)


def test_to_device_batch_missing_keys():
    batch = {"audio": torch.randn(2, 6)}
    with pytest.raises(KeyError):
        train._to_device_batch(batch)


def test_check_finite_tensor_raises():
    bad = torch.tensor([1.0, float("inf")])
    with pytest.raises(FloatingPointError):
        train._check_finite_tensor(bad, "bad")


def test_save_and_load_checkpoint_roundtrip(tmp_path):
    model = nn.Linear(1, 2)
    for param in model.parameters():
        nn.init.constant_(param, 0.5)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3)

    ckpt_path = tmp_path / "checkpoint.pth"
    train._save_checkpoint(
        save_path=str(ckpt_path),
        epoch=3,
        model=model,
        optimizer=optimizer,
        best_val_accuracy=0.8,
        val_accuracy=0.7,
        args=_make_args(),
        scheduler=None,
    )

    new_model = nn.Linear(1, 2)
    new_optimizer = optim.AdamW(new_model.parameters(), lr=1e-3)

    loaded_epoch, best_val = train._load_checkpoint(
        model=new_model,
        optimizer=new_optimizer,
        load_path=str(ckpt_path),
        resume_optimizer=True,
    )

    assert loaded_epoch == 3
    assert best_val == pytest.approx(0.8)
    for param in new_model.parameters():
        assert torch.allclose(param, torch.full_like(param, 0.5))


def test_load_checkpoint_raw_state_dict(tmp_path):
    model = nn.Linear(1, 2)
    for param in model.parameters():
        nn.init.constant_(param, -0.25)

    raw_path = tmp_path / "raw_state.pth"
    torch.save(model.state_dict(), raw_path)

    new_model = nn.Linear(1, 2)
    optimizer = optim.AdamW(new_model.parameters(), lr=1e-3)

    loaded_epoch, best_val = train._load_checkpoint(
        model=new_model,
        optimizer=optimizer,
        load_path=str(raw_path),
        resume_optimizer=False,
    )

    assert loaded_epoch == 0
    assert best_val == float("-inf")
    for param in new_model.parameters():
        assert torch.allclose(param, torch.full_like(param, -0.25))


def test_train_one_epoch_smoke():
    model = DummyFusionModel(num_classes=4)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler(device=train.DEVICE.type, enabled=False)
    loader = [_make_batch(2, 4), _make_batch(2, 4)]

    metrics = train.train_one_epoch(
        model=model,
        loader=loader,
        criterion=nn.CrossEntropyLoss(),
        optimizer=optimizer,
        scaler=scaler,
        amp_enabled=False,
        epoch=1,
        total_epochs=1,
        args=_make_args(),
    )

    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert metrics["loss"] >= 0.0


def test_evaluate_one_epoch_smoke():
    model = DummyFusionModel(num_classes=4)
    loader = [_make_batch(2, 4), _make_batch(2, 4)]

    metrics = train.evaluate_one_epoch(
        model=model,
        loader=loader,
        criterion=nn.CrossEntropyLoss(),
        amp_enabled=False,
        epoch=1,
        total_epochs=1,
        args=_make_args(),
    )

    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert metrics["loss"] >= 0.0
