"""Production training script for ViViT-based facial emotion classification."""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import GradScaler
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import DEVICE
from src.data import *  # imports RAVDESSVideoLandmarkDataset, collate_video_landmark_fn
from src.models import *  # imports VideoFeatureExtractor

try:
    import wandb
except ImportError:
    wandb = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Train ViViT for facial emotion recognition")

    # Data inputs
    parser.add_argument(
        "--train_vid_dir",
        type=str,
        default="./data/processed/video_augmented_vivit/video",
        help="Directory with training video .npy files.",
    )
    parser.add_argument(
        "--train_landmark_dir",
        type=str,
        default="./data/processed/video_augmented_vivit/landmarks",
        help="Directory with training landmark .npy files.",
    )
    parser.add_argument(
        "--val_vid_dir",
        type=str,
        default="./data/processed/val_vivit_npy/video",
        help="Directory with validation video .npy files.",
    )
    parser.add_argument(
        "--val_landmarks_dir",
        type=str,
        default="./data/processed/val_vivit_npy/landmarks",
        help="Directory with validation landmark .npy files.",
    )
    parser.add_argument(
        "--test_vid_dir",
        type=str,
        default="./data/processed/test_vivit_npy/video",
        help="Directory with test video .npy files.",
    )
    parser.add_argument(
        "--test_landmarks_dir",
        type=str,
        default="./data/processed/test_vivit_npy/landmarks",
        help="Directory with test landmark .npy files.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        choices=["train", "val", "test", "all"],
        help="Legacy argument kept for CLI compatibility.",
    )

    # Model/training hyperparameters
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=15, help="Batch size.")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate.")
    parser.add_argument("--weight_decay", type=float, default=1e-3, help="AdamW weight decay.")
    parser.add_argument("--max_grad_norm", type=float, default=1.0, help="Gradient clipping max norm.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable deterministic cuDNN behavior (can be slower).",
    )
    parser.add_argument(
        "--num-workers",
        dest="num_workers",
        type=int,
        default=0,
        help="Number of DataLoader workers.",
    )
    parser.add_argument(
        "--no_amp",
        action="store_true",
        help="Disable AMP. By default AMP is enabled on CUDA.",
    )

    # Data behavior
    parser.add_argument(
        "--train_augmentation",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply synchronized augmentations on training samples.",
    )
    parser.add_argument(
        "--train_oversample",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use built-in train oversampling in the dataset.",
    )

    # Model architecture
    parser.add_argument("--freeze_layers", type=int, default=8, help="Number of lower ViViT layers to freeze.")
    parser.add_argument(
        "--gradient_checkpointing",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable gradient checkpointing in ViViT backbone.",
    )
    parser.add_argument("--dropout", type=float, default=0.3, help="Dropout in classifier head.")
    parser.add_argument("--num_classes", type=int, default=8, help="Number of emotion classes.")

    # LR scheduler
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default="cosine",
        choices=["none", "step", "cosine", "reduce_on_plateau"],
        help="Learning rate scheduler type.",
    )
    parser.add_argument("--step_size", type=int, default=5, help="StepLR step size (epochs).")
    parser.add_argument("--gamma", type=float, default=0.5, help="StepLR gamma.")
    parser.add_argument(
        "--T_max",
        type=int,
        default=None,
        help="CosineAnnealingLR T_max in epochs. Defaults to --epochs.",
    )
    parser.add_argument("--eta_min", type=float, default=0.0, help="CosineAnnealingLR eta_min.")
    parser.add_argument(
        "--plateau_patience",
        "--patience",
        dest="plateau_patience",
        type=int,
        default=2,
        help="ReduceLROnPlateau patience.",
    )
    parser.add_argument(
        "--plateau_factor",
        "--factor",
        dest="plateau_factor",
        type=float,
        default=0.5,
        help="ReduceLROnPlateau factor.",
    )
    parser.add_argument(
        "--plateau_min_lr",
        "--min_lr",
        dest="plateau_min_lr",
        type=float,
        default=1e-8,
        help="ReduceLROnPlateau min_lr.",
    )
    parser.add_argument(
        "--plateau_metric",
        type=str,
        default="val_loss",
        choices=["val_loss", "val_acc"],
        help="Metric monitored by ReduceLROnPlateau.",
    )

    # Early stopping
    parser.add_argument(
        "--early_stopping",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable early stopping.",
    )
    parser.add_argument(
        "--es_monitor",
        type=str,
        default="val_loss",
        choices=["val_loss", "val_acc"],
        help="Metric monitored by early stopping.",
    )
    parser.add_argument("--es_patience", type=int, default=5, help="Early stopping patience.")
    parser.add_argument("--es_min_delta", type=float, default=1e-4, help="Minimum improvement threshold.")
    parser.add_argument(
        "--es_start_epoch",
        type=int,
        default=1,
        help="Epoch after which early stopping becomes active.",
    )

    # Tracking/checkpoints
    parser.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=True, help="Enable Weights & Biases logging.")
    parser.add_argument("--wandb_project", type=str, default="video-face-emotion-recognition", help="wandb project name.")
    parser.add_argument("--wandb_run_name", type=str, default=None, help="Optional wandb run name.")
    parser.add_argument("--save_path", type=str, default="./models/vivit/final.pth", help="Path for final checkpoint.")
    parser.add_argument("--best_save_path", type=str, default="./models/vivit/best_model.pth", help="Path for best checkpoint.")
    return parser.parse_args()


def _validate_positive(name: str, value: float) -> None:
    if value <= 0:
        raise ValueError(f"{name} must be > 0, got {value}")


def validate_args(args: argparse.Namespace) -> None:
    _validate_positive("epochs", args.epochs)
    _validate_positive("batch_size", args.batch_size)
    _validate_positive("lr", args.lr)
    _validate_positive("weight_decay", args.weight_decay)
    _validate_positive("max_grad_norm", args.max_grad_norm)
    if args.num_workers < 0:
        raise ValueError(f"num_workers must be >= 0, got {args.num_workers}")
    if args.freeze_layers < 0:
        raise ValueError("freeze_layers must be >= 0")
    if not 0.0 <= args.dropout < 1.0:
        raise ValueError(f"dropout must be in [0,1), got {args.dropout}")
    if args.num_classes <= 1:
        raise ValueError("num_classes must be > 1")
    if args.step_size <= 0:
        raise ValueError("step_size must be > 0")
    if not 0.0 < args.gamma <= 1.0:
        raise ValueError(f"gamma must be in (0, 1], got {args.gamma}")
    if args.T_max is not None and args.T_max <= 0:
        raise ValueError("T_max must be > 0 when provided")
    if args.eta_min < 0.0:
        raise ValueError("eta_min must be >= 0")
    if args.plateau_patience < 0:
        raise ValueError("plateau_patience must be >= 0")
    if not 0.0 < args.plateau_factor < 1.0:
        raise ValueError(f"plateau_factor must be in (0, 1), got {args.plateau_factor}")
    if args.plateau_min_lr < 0.0:
        raise ValueError("plateau_min_lr must be >= 0")
    if args.es_patience < 0:
        raise ValueError("es_patience must be >= 0")
    if args.es_min_delta < 0.0:
        raise ValueError("es_min_delta must be >= 0")
    if args.es_start_epoch < 1:
        raise ValueError("es_start_epoch must be >= 1")
    if not args.save_path.strip():
        raise ValueError("save_path cannot be empty")
    if not args.best_save_path.strip():
        raise ValueError("best_save_path cannot be empty")


def set_seed(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class ViViTClassifier(nn.Module):
    def __init__(
        self,
        num_classes: int = 8,
        freeze_layers: int = 8,
        gradient_checkpointing: bool = False,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.video_backbone = VideoFeatureExtractor(
            freeze_layers=freeze_layers,
            gradient_checkpointing=gradient_checkpointing,
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(768),
            nn.Dropout(dropout),
            nn.Linear(768, 384),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(384, num_classes),
        )

    def forward(self, video: torch.Tensor) -> torch.Tensor:
        _, pooled = self.video_backbone(video)
        return self.classifier(pooled)


def _disable_oversampling_for_eval(dataset: Any) -> None:
    dataset.expanded_indices = list(range(len(dataset.samples)))


def _build_loader(
    video_dir: str,
    landmark_dir: str,
    split: str,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    apply_augmentation: bool,
    oversample: bool,
    shuffle: bool,
) -> tuple[Any, DataLoader]:
    if not Path(video_dir).is_dir():
        raise FileNotFoundError(f"Missing directory: {video_dir}")
    if not Path(landmark_dir).is_dir():
        raise FileNotFoundError(f"Missing directory: {landmark_dir}")

    dataset = RAVDESSVideoLandmarkDataset(
        video_dir=video_dir,
        landmark_dir=landmark_dir,
        split=split,
        clip_len=32,
        apply_augmentation=apply_augmentation,
    )
    if not oversample:
        _disable_oversampling_for_eval(dataset)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_video_landmark_fn,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
    )
    return dataset, loader


def _monitor_mode(metric_name: str) -> Literal["min", "max"]:
    return "min" if metric_name == "val_loss" else "max"


def _is_improved(current: float, best: float, mode: Literal["min", "max"], min_delta: float) -> bool:
    if mode == "min":
        return current < (best - min_delta)
    return current > (best + min_delta)


def _build_scheduler(
    optimizer: optim.Optimizer,
    args: argparse.Namespace,
) -> tuple[optim.lr_scheduler._LRScheduler | optim.lr_scheduler.ReduceLROnPlateau | None, Literal["epoch", "metric"]]:
    if args.lr_scheduler == "none":
        return None, "epoch"
    if args.lr_scheduler == "step":
        return optim.lr_scheduler.StepLR(optimizer, step_size=args.step_size, gamma=args.gamma), "epoch"
    if args.lr_scheduler == "cosine":
        t_max = args.T_max if args.T_max is not None else args.epochs
        return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t_max, eta_min=args.eta_min), "epoch"
    return (
        optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=_monitor_mode(args.plateau_metric),
            factor=args.plateau_factor,
            patience=args.plateau_patience,
            min_lr=args.plateau_min_lr,
        ),
        "metric",
    )


def _save_checkpoint(
    path: Path,
    epoch: int,
    model: nn.Module,
    optimizer: optim.Optimizer,
    scheduler: optim.lr_scheduler._LRScheduler | optim.lr_scheduler.ReduceLROnPlateau | None,
    args: argparse.Namespace,
    best_val_accuracy: float,
    metrics: dict[str, float],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "best_val_accuracy": best_val_accuracy,
            "metrics": metrics,
            "args": vars(args),
        },
        str(path),
    )


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    scaler: GradScaler,
    amp_enabled: bool,
    max_grad_norm: float,
) -> dict[str, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    optimizer_steps = 0

    progress = tqdm(loader, desc="Training", leave=False)
    for batch in progress:
        video = batch["video"].to(DEVICE, non_blocking=True)
        labels = batch["label"].to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=amp_enabled):
            logits = model(video)
            loss = criterion(logits, labels)

        batch_size = int(labels.size(0))
        total_loss += float(loss.item()) * batch_size
        preds = torch.argmax(logits, dim=1)
        total_correct += int((preds == labels).sum().item())
        total_samples += batch_size

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)

        prev_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        current_scale = scaler.get_scale()
        if current_scale >= prev_scale:
            optimizer_steps += 1

        progress.set_postfix(
            loss=f"{(total_loss / max(total_samples, 1)):.4f}",
            acc=f"{(total_correct / max(total_samples, 1)):.4f}",
        )

    if total_samples == 0:
        raise RuntimeError("Training loader produced zero samples.")

    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
        "optimizer_steps": float(optimizer_steps),
    }


@torch.no_grad()
def evaluate_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    amp_enabled: bool,
    desc: str = "Validation",
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    progress = tqdm(loader, desc=desc, leave=False)
    for batch in progress:
        video = batch["video"].to(DEVICE, non_blocking=True)
        labels = batch["label"].to(DEVICE, non_blocking=True)

        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=amp_enabled):
            logits = model(video)
            loss = criterion(logits, labels)

        batch_size = int(labels.size(0))
        total_loss += float(loss.item()) * batch_size
        preds = torch.argmax(logits, dim=1)
        total_correct += int((preds == labels).sum().item())
        total_samples += batch_size

        progress.set_postfix(
            loss=f"{(total_loss / max(total_samples, 1)):.4f}",
            acc=f"{(total_correct / max(total_samples, 1)):.4f}",
        )

    if total_samples == 0:
        raise RuntimeError(f"{desc} loader produced zero samples.")

    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
    }


def _maybe_init_wandb(args: argparse.Namespace) -> bool:
    if not args.wandb:
        return False
    if wandb is None:
        raise ImportError("wandb is not installed. Install it or run with --no-wandb.")
    run_name = args.wandb_run_name or f"vivit_lr{args.lr}_bs{args.batch_size}"
    wandb.init(project=args.wandb_project, name=run_name, config=vars(args))
    return True


def train_video_model(args: argparse.Namespace) -> None:
    validate_args(args)
    set_seed(args.seed, deterministic=args.deterministic)
    print(f"Training on device: {DEVICE}")

    pin_memory = DEVICE.type == "cuda"
    train_dataset, train_loader = _build_loader(
        video_dir=args.train_vid_dir,
        landmark_dir=args.train_landmark_dir,
        split="train",
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        apply_augmentation=args.train_augmentation,
        oversample=args.train_oversample,
        shuffle=True,
    )
    val_dataset, val_loader = _build_loader(
        video_dir=args.val_vid_dir,
        landmark_dir=args.val_landmarks_dir,
        split="val",
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        apply_augmentation=False,
        oversample=False,
        shuffle=False,
    )

    if len(train_loader) == 0:
        raise RuntimeError("Training DataLoader has zero batches.")
    if len(val_loader) == 0:
        raise RuntimeError("Validation DataLoader has zero batches.")

    print(f"Train samples (expanded): {len(train_dataset)}")
    print(f"Validation samples (unique): {len(val_dataset)}")

    model = ViViTClassifier(
        num_classes=args.num_classes,
        freeze_layers=args.freeze_layers,
        gradient_checkpointing=args.gradient_checkpointing,
        dropout=args.dropout,
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler, scheduler_step_mode = _build_scheduler(optimizer, args)

    amp_enabled = (DEVICE.type == "cuda") and (not args.no_amp)
    scaler = GradScaler(device=DEVICE.type, enabled=amp_enabled)

    wandb_enabled = _maybe_init_wandb(args)

    best_val_acc = float("-inf")
    monitor_name = args.es_monitor
    monitor_mode = _monitor_mode(monitor_name)
    best_monitor_value = float("inf") if monitor_mode == "min" else float("-inf")
    epochs_without_improvement = 0
    last_epoch = 0
    last_val_metrics: dict[str, float] = {"loss": float("nan"), "accuracy": float("nan")}

    try:
        for epoch in range(1, args.epochs + 1):
            train_metrics = train_one_epoch(
                model=model,
                loader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                scaler=scaler,
                amp_enabled=amp_enabled,
                max_grad_norm=args.max_grad_norm,
            )
            val_metrics = evaluate_one_epoch(
                model=model,
                loader=val_loader,
                criterion=criterion,
                amp_enabled=amp_enabled,
                desc="Validation",
            )
            last_epoch = epoch
            last_val_metrics = val_metrics
            best_val_acc = max(best_val_acc, float(val_metrics["accuracy"]))

            monitor_value = float(val_metrics["loss"] if monitor_name == "val_loss" else val_metrics["accuracy"])
            improved = _is_improved(
                current=monitor_value,
                best=best_monitor_value,
                mode=monitor_mode,
                min_delta=args.es_min_delta,
            )
            if improved:
                best_monitor_value = monitor_value
                epochs_without_improvement = 0
                _save_checkpoint(
                    path=Path(args.best_save_path),
                    epoch=epoch,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    args=args,
                    best_val_accuracy=best_val_acc,
                    metrics={
                        "train_loss": float(train_metrics["loss"]),
                        "train_accuracy": float(train_metrics["accuracy"]),
                        "val_loss": float(val_metrics["loss"]),
                        "val_accuracy": float(val_metrics["accuracy"]),
                        "monitor_value": monitor_value,
                    },
                )
                print(
                    f"Saved best checkpoint to {args.best_save_path} "
                    f"({monitor_name}={monitor_value:.4f})"
                )
            else:
                epochs_without_improvement += 1

            if scheduler is not None and train_metrics["optimizer_steps"] > 0:
                if scheduler_step_mode == "metric":
                    metric_name = args.plateau_metric
                    metric_value = float(val_metrics["loss"] if metric_name == "val_loss" else val_metrics["accuracy"])
                    scheduler.step(metric_value)
                else:
                    scheduler.step()

            current_lr = float(optimizer.param_groups[0]["lr"])
            print(
                f"Epoch [{epoch}/{args.epochs}] "
                f"train_loss={train_metrics['loss']:.4f} train_acc={train_metrics['accuracy']:.4f} "
                f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.4f} "
                f"lr={current_lr:.3e} {monitor_name}={monitor_value:.4f} "
                f"patience={epochs_without_improvement}/{args.es_patience}"
            )

            if wandb_enabled:
                wandb.log(
                    {
                        "epoch": epoch,
                        "train/loss": float(train_metrics["loss"]),
                        "train/accuracy": float(train_metrics["accuracy"]),
                        "train/optimizer_steps": int(train_metrics["optimizer_steps"]),
                        "val/loss": float(val_metrics["loss"]),
                        "val/accuracy": float(val_metrics["accuracy"]),
                        "learning_rate": current_lr,
                        "early_stopping/monitor_name": monitor_name,
                        "early_stopping/monitor_value": monitor_value,
                        "early_stopping/best_value": best_monitor_value,
                        "early_stopping/patience_counter": epochs_without_improvement,
                    }
                )

            if (
                args.early_stopping
                and epoch >= args.es_start_epoch
                and epochs_without_improvement >= args.es_patience
            ):
                print(
                    "Early stopping triggered: "
                    f"no {monitor_name} improvement > {args.es_min_delta} "
                    f"for {args.es_patience} epochs."
                )
                break
    finally:
        _save_checkpoint(
            path=Path(args.save_path),
            epoch=last_epoch,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            args=args,
            best_val_accuracy=best_val_acc,
            metrics={
                "val_loss": float(last_val_metrics["loss"]),
                "val_accuracy": float(last_val_metrics["accuracy"]),
                "best_monitor_value": float(best_monitor_value),
            },
        )
        print(f"Saved final checkpoint to {args.save_path}")
        if wandb_enabled:
            wandb.finish()


def main() -> None:
    args = parse_args()
    train_video_model(args)


if __name__ == "__main__":
    main()
