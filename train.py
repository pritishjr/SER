"""
Multimodal fusion training script for speech emotion recognition.

This trainer is designed to be debug-friendly and resilient:
- checks data paths and batch structure before heavy compute
- logs tensor statistics in debug mode
- guards against NaN/Inf in logits, loss, and gradients
- handles gradient accumulation including last-step flush
- loads both raw state_dict files and structured checkpoint dicts
"""

from __future__ import annotations

import argparse
import os
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import GradScaler
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import DEVICE
from src import MultimodalData, collate_fn
from src.data.ravdess import parse_ravdess_filename
from src.models.fusion_model import FusionModel

try:
    import wandb
except ImportError:
    wandb = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Training the Fusion Model")

    #hyperparameters
    parser.add_argument("--epochs", type=int, default=30, help="Number of epochs to run this invocation.")
    parser.add_argument("--lr", type=float, default=1e-5, help="Learning rate.")
    parser.add_argument("--batch_size", type=int, default=10, help="Batch size.")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="AdamW weight decay.")
    parser.add_argument("--accum_steps", type=int, default=1, help="Gradient accumulation steps.")
    parser.add_argument("--max_grad_norm", type=float, default=1.0, help="Gradient clipping norm.")

    # learning rate scheduler
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default="cosine",
        choices=["none", "step", "cosine", "reduce_on_plateau"],
        help="Learning rate scheduler to use.",
    )
    parser.add_argument("--step_size", type=int, default=5, help="Step size (epochs) for StepLR scheduler.")
    parser.add_argument("--gamma", type=float, default=0.5, help="Gamma (multiplicative factor) for StepLR.")
    parser.add_argument(
        "--T_max",
        type=int,
        default=None,
        help="T_max (in epochs) for CosineAnnealingLR. Defaults to num epochs if None.",
    )
    parser.add_argument("--patience", type=int, default=2, help="Patience (epochs) for ReduceLROnPlateau.")
    parser.add_argument("--factor", type=float, default=0.5, help="Factor for ReduceLROnPlateau (lr *= factor).")
    parser.add_argument("--min_lr", type=float, default=1e-8, help="Minimum learning rate for ReduceLROnPlateau.")

    # early stopping
    parser.add_argument(
        "--early_stopping",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable early stopping based on validation metric.",
    )
    parser.add_argument(
        "--es_monitor",
        type=str,
        default="val_loss",
        choices=["val_loss", "val_acc"],
        help="Which metric to monitor for early stopping.",
    )
    parser.add_argument("--es_patience", type=int, default=5, help="Early stopping patience in epochs.")
    parser.add_argument(
        "--es_min_delta",
        type=float,
        default=1e-4,
        help="Minimum change to qualify as improvement for early stopping.",
    )

    parser.add_argument(
        "--save_path",
        type=str,
        default=None,
        help="Optional explicit path for the final .pth checkpoint. If omitted, a hyperparameter-based filename is used.",
    )
    parser.add_argument(
        "--best_save_path",
        type=str,
        default=None,
        help="Optional explicit path for the best validation .pth checkpoint. Defaults to ./models/<run_name>_best.pth.",
    )
    parser.add_argument("--load_path", type=str, default=None, help="Path to load pre-trained checkpoint/state_dict.")
    
    parser.add_argument(
        "--resume_training",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="If true and load_path is set, continue epoch numbering from loaded checkpoint.",
    )
    parser.add_argument(
        "--resume_optimizer",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="If true and optimizer state exists in checkpoint, restore it.",
    )
    
    parser.add_argument("--use_mask", action="store_true", help="Enable Walrus Optimizer mask in classifier.")
    parser.add_argument("--mask_path", type=str, default="./optimal_wo_mask.npy", help="Path to the WO mask .npy file.")

    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Enable gradient checkpointing on HuBERT/ViViT backbones.",
    )
    parser.add_argument(
        "--freeze_audio_cnn",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Freeze HuBERT CNN feature extractor.",
    )
    parser.add_argument("--freeze_audio_layers", type=int, default=8, help="Number of lower HuBERT layers to freeze.")
    parser.add_argument("--freeze_video_layers", type=int, default=8, help="Number of lower ViViT layers to freeze.")

    parser.add_argument("--train_audio_dir", type=str, default="./data/processed/audio-hubert-npy", help="TRAIN directory containing audio .npy files.") #needs actor splitting.
    parser.add_argument("--train_video_dir", type=str, default="./data/processed/video_augmented_vivit/video", help="TRAIN directory containing video .npy files.")
    parser.add_argument("--val_audio_dir", type=str, default="./data/processed/audio-npy", help="VAL audio directory .npy files") #needs actor splitting.
    parser.add_argument("--val_video_dir", type=str, default="./data/processed/val_vivit_npy/video")
    parser.add_argument("--num_workers", type=int, default=0, help="Number of DataLoader workers.")
    parser.add_argument(
        "--drop_last",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Drop last incomplete training batch.",
    )

    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable deterministic behavior (can be slower).",
    )

    parser.add_argument("--debug", action="store_true", help="Enable detailed debug logs.")
    parser.add_argument("--debug_batches", type=int, default=2, help="How many first batches to print in debug mode.")
    parser.add_argument("--log_every", type=int, default=10, help="Progress update interval (steps).")
    parser.add_argument(
        "--detect_anomaly",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable torch autograd anomaly detection (slow, useful for debugging).",
    )

    parser.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=True, help="Enable Weights and Biases logging.")
    parser.add_argument("--wandb_project", type=str, default="multimodal-emotion-recognition", help="wandb project name.")
    parser.add_argument("--wandb_run_name", type=str, default=None, help="Optional wandb run name.")
    parser.add_argument("--no_amp", action="store_true", help="Disable automatic mixed precision (use full precision)")

    return parser.parse_args()


def _validate_positive(name: str, value: float) -> None:
    if value <= 0:
        raise ValueError(f"{name} must be > 0, got {value}")


def validate_args(args: argparse.Namespace) -> None:
    _validate_positive("epochs", args.epochs)
    _validate_positive("batch_size", args.batch_size)
    _validate_positive("lr", args.lr)
    _validate_positive("accum_steps", args.accum_steps)
    _validate_positive("max_grad_norm", args.max_grad_norm)
    if args.num_workers < 0:
        raise ValueError(f"num_workers must be >= 0, got {args.num_workers}")
    if args.freeze_audio_layers < 0 or args.freeze_video_layers < 0:
        raise ValueError("freeze layer counts must be >= 0")
    if args.save_path is not None and not args.save_path.strip():
        raise ValueError("save_path cannot be an empty string")
    if args.best_save_path is not None and not args.best_save_path.strip():
        raise ValueError("best_save_path cannot be an empty string")


def _compact_float(value: float) -> str:
    return format(value, ".6g").replace(".", "p").replace("e-0", "e-")


def _build_run_name(args: argparse.Namespace) -> str:
    mask_tag = "maskon" if args.use_mask else "maskoff"
    amp_tag = "fp32" if args.no_amp else "amp"
    return (
        f"fusion_bs{args.batch_size}_ep{args.epochs}_lr{_compact_float(args.lr)}_"
        f"wd{_compact_float(args.weight_decay)}_acc{args.accum_steps}_"
        f"{args.lr_scheduler}_{mask_tag}_{amp_tag}_seed{args.seed}"
    )


def _resolve_final_save_path(args: argparse.Namespace, run_name: str, final_epoch: int) -> Path:
    if args.save_path is None:
        return Path("./models") / f"{run_name}_finalep{final_epoch}.pth"

    explicit_path = Path(args.save_path)
    if explicit_path.suffix.lower() != ".pth":
        explicit_path = explicit_path.with_suffix(".pth")
    return explicit_path


def set_seed(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _resolve_best_save_path(args: argparse.Namespace, run_name: str) -> Path:
    if args.best_save_path is None:
        return Path("./models") / f"{run_name}_best.pth"
    explicit_path = Path(args.best_save_path)
    if explicit_path.suffix.lower() != ".pth":
        explicit_path = explicit_path.with_suffix(".pth")
    return explicit_path


def _extract_label_from_filename(filename: str) -> Optional[int]:
    parsed = parse_ravdess_filename(filename)
    return parsed[1] if parsed is not None else None


def _describe_split(dataset: MultimodalData, split_name: str) -> None:
    print(f"[{split_name}] samples: {len(dataset)}")
    labels = [_extract_label_from_filename(name) for name in getattr(dataset, "filenames", [])]
    labels = [x for x in labels if x is not None]
    if labels:
        counts = Counter(labels)
        ordered_counts = {k: counts[k] for k in sorted(counts)}
        print(f"[{split_name}] label distribution: {ordered_counts}")

#checking whether the files exist in the said directory.
def _validate_data_dirs(audio_dir: str, video_dir: str) -> None:
    if not os.path.isdir(audio_dir):
        raise FileNotFoundError(f"Audio directory not found: {audio_dir}")
    if not os.path.isdir(video_dir):
        raise FileNotFoundError(f"Video directory not found: {video_dir}")

    audio_files = [f for f in os.listdir(audio_dir) if f.endswith(".npy")]
    video_files = [f for f in os.listdir(video_dir) if f.endswith(".npy")]
    if not audio_files:
        raise RuntimeError(f"No .npy files found in audio directory: {audio_dir}")
    if not video_files:
        raise RuntimeError(f"No .npy files found in video directory: {video_dir}")


def _to_device_batch(batch: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    expected_keys = {"audio", "video", "attention_mask", "label"}
    missing = expected_keys.difference(batch.keys())
    if missing:
        raise KeyError(f"Batch is missing required keys: {sorted(missing)}")

    audio = batch["audio"].to(DEVICE, non_blocking=True)
    video = batch["video"].to(DEVICE, non_blocking=True)
    attention_mask = batch["attention_mask"].to(DEVICE, non_blocking=True)
    labels = batch["label"].to(DEVICE, non_blocking=True)

    if audio.ndim != 2:
        raise ValueError(f"Expected audio shape (B, T), got {tuple(audio.shape)}")
    if video.ndim != 5:
        raise ValueError(f"Expected video shape (B, T, C, H, W), got {tuple(video.shape)}")
    if attention_mask.shape != audio.shape:
        raise ValueError(
            f"Expected attention_mask shape {tuple(audio.shape)}, got {tuple(attention_mask.shape)}"
        )
    if labels.ndim != 1:
        raise ValueError(f"Expected labels shape (B,), got {tuple(labels.shape)}")

    if audio.size(0) != video.size(0) or audio.size(0) != labels.size(0):
        raise ValueError(
            "Batch size mismatch across modalities: "
            f"audio={audio.size(0)}, video={video.size(0)}, labels={labels.size(0)}"
        )

    return audio, video, attention_mask, labels


def _check_finite_tensor(tensor: torch.Tensor, name: str) -> None:
    # Ensure we convert the single-element tensor to a Python bool
    if not torch.isfinite(tensor).all().item():
        raise FloatingPointError(f"Non-finite values detected in {name}")


def _debug_tensor(name: str, tensor: torch.Tensor) -> str:
    shape = tuple(tensor.shape)
    dtype = tensor.dtype
    if tensor.is_floating_point():
        # `.all()` returns a single-element tensor; use `.item()` to get a Python bool
        finite = torch.isfinite(tensor).all().item()
        min_val = float(tensor.min().item())
        max_val = float(tensor.max().item())
        return f"{name}: shape={shape} dtype={dtype} finite={finite} min={min_val:.4f} max={max_val:.4f}"
    return f"{name}: shape={shape} dtype={dtype}"


def _debug_batch_snapshot(
    stage: str,
    epoch: int,
    step: int,
    audio: torch.Tensor,
    video: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
) -> None:
    print(f"[{stage} DEBUG] epoch={epoch} step={step}")
    print(" ", _debug_tensor("audio", audio))
    print(" ", _debug_tensor("video", video))
    print(" ", _debug_tensor("attention_mask", attention_mask))
    print(" ", _debug_tensor("labels", labels))

    valid_lengths = attention_mask.sum(dim=1).detach().cpu().tolist()
    print(f"  valid_audio_lengths: {valid_lengths}")

    unique, counts = torch.unique(labels.detach().cpu(), return_counts=True)
    label_hist = {int(k): int(v) for k, v in zip(unique.tolist(), counts.tolist())}
    print(f"  label_histogram: {label_hist}")

    if DEVICE.type == "cuda":
        allocated_gb = torch.cuda.memory_allocated() / (1024 ** 3)
        reserved_gb = torch.cuda.memory_reserved() / (1024 ** 3)
        print(f"  cuda_memory_gb: allocated={allocated_gb:.3f}, reserved={reserved_gb:.3f}")


def _load_checkpoint(
    model: nn.Module,
    optimizer: optim.Optimizer,
    load_path: str,
    resume_optimizer: bool,
    scheduler: Optional[optim.lr_scheduler._LRScheduler] = None,
) -> Tuple[int, float]:
    if not os.path.isfile(load_path):
        raise FileNotFoundError(f"Checkpoint path not found: {load_path}")

    checkpoint = torch.load(load_path, map_location=DEVICE)
    loaded_epoch = 0
    loaded_best_val = float("-inf")

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        loaded_epoch = int(checkpoint.get("epoch", 0))
        loaded_best_val = float(
            checkpoint.get("best_val_accuracy", checkpoint.get("val_accuracy", float("-inf")))
        )
        if resume_optimizer and "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if resume_optimizer and scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        print(
            f"Loaded checkpoint dict from {load_path} "
            f"(epoch={loaded_epoch}, best_val_accuracy={loaded_best_val:.4f})"
        )
    elif isinstance(checkpoint, dict):
        model.load_state_dict(checkpoint, strict=True)
        print(f"Loaded raw state_dict from {load_path}")
    else:
        raise TypeError(
            f"Unsupported checkpoint format in {load_path}. "
            "Expected a dict with model_state_dict or a raw state_dict dict."
        )

    return loaded_epoch, loaded_best_val


def _save_checkpoint(
    save_path: str,
    epoch: int,
    model: nn.Module,
    optimizer: optim.Optimizer,
    best_val_accuracy: float,
    val_accuracy: float,
    args: argparse.Namespace,
    scheduler: Optional[optim.lr_scheduler._LRScheduler] = None,
) -> None:
    payload = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "best_val_accuracy": best_val_accuracy,
        "val_accuracy": val_accuracy,
        "args": vars(args),
    }
    torch.save(payload, save_path)


def _init_wandb(args: argparse.Namespace, run_name: str) -> bool:
    if not args.wandb:
        return False
    if wandb is None:
        raise ImportError("wandb is not installed. Install it or run with --no-wandb")

    wandb_name = args.wandb_run_name or run_name
    wandb.init(project=args.wandb_project, name=wandb_name, config=vars(args))
    return True


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    scaler: GradScaler,
    amp_enabled: bool,
    epoch: int,
    total_epochs: int,
    args: argparse.Namespace,
) -> Dict[str, float]:
    model.train()

    accum_steps = max(1, args.accum_steps)
    running_loss = 0.0
    correct = 0
    total = 0
    last_grad_norm = 0.0

    optimizer.zero_grad(set_to_none=True)

    num_batches = len(loader)
    progress = tqdm(loader, desc=f"Train [{epoch}/{total_epochs}]", leave=False)
    for step, batch in enumerate(progress, start=1):
        audio, video, attention_mask, labels = _to_device_batch(batch)

        if args.debug and step <= args.debug_batches:
            _debug_batch_snapshot("TRAIN", epoch, step, audio, video, attention_mask, labels)

        window_start = ((step - 1) // accum_steps) * accum_steps
        window_size = min(accum_steps, num_batches - window_start)

        try:
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=amp_enabled):
                logits = model(audio, video, audio_attention_mask=attention_mask, debug=args.debug and step <= args.debug_batches)
                loss = criterion(logits, labels)

            _check_finite_tensor(logits, "train logits")
            _check_finite_tensor(loss.detach(), "train loss")

            scaled_loss = loss / window_size
            scaler.scale(scaled_loss).backward()
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and DEVICE.type == "cuda":
                print("CUDA OOM during train step. Clearing cache before raising the error.")
                torch.cuda.empty_cache()
            raise

        should_step = (step % accum_steps == 0) or (step == num_batches)
        if should_step:
            scaler.unscale_(optimizer)
            grad_norm = clip_grad_norm_(model.parameters(), max_norm=args.max_grad_norm)
            grad_norm_value = float(grad_norm)
            if np.isfinite(grad_norm_value):
                last_grad_norm = grad_norm_value
            elif not amp_enabled:
                raise FloatingPointError(f"Non-finite gradient norm in FP32: {grad_norm_value}")

            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        running_loss += float(loss.item())
        predictions = torch.argmax(logits, dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

        if step % max(1, args.log_every) == 0 or step == len(loader):
            progress.set_postfix(
                loss=f"{(running_loss / step):.4f}",
                acc=f"{(correct / max(total, 1)):.4f}",
                grad=f"{last_grad_norm:.3f}",
            )

    return {
        "loss": running_loss / max(len(loader), 1),
        "accuracy": correct / max(total, 1),
        "grad_norm": last_grad_norm,
    }


@torch.no_grad()
def evaluate_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    amp_enabled: bool,
    epoch: int,
    total_epochs: int,
    args: argparse.Namespace,
) -> Dict[str, float]:
    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    progress = tqdm(loader, desc=f"Val   [{epoch}/{total_epochs}]", leave=False)
    for step, batch in enumerate(progress, start=1):
        audio, video, attention_mask, labels = _to_device_batch(batch)

        if args.debug and step <= args.debug_batches:
            _debug_batch_snapshot("VAL", epoch, step, audio, video, attention_mask, labels)

        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=amp_enabled):
            logits = model(audio, video, audio_attention_mask=attention_mask, debug=args.debug and step <= args.debug_batches)
            loss = criterion(logits, labels)

        _check_finite_tensor(logits, "val logits")
        _check_finite_tensor(loss.detach(), "val loss")

        running_loss += float(loss.item())
        predictions = torch.argmax(logits, dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

        if step % max(1, args.log_every) == 0 or step == len(loader):
            progress.set_postfix(
                loss=f"{(running_loss / step):.4f}",
                acc=f"{(correct / max(total, 1)):.4f}",
            )

    return {
        "loss": running_loss / max(len(loader), 1),
        "accuracy": correct / max(total, 1),
    }


def train(args: argparse.Namespace) -> None:
    validate_args(args)
    set_seed(args.seed, deterministic=args.deterministic)

    if args.detect_anomaly:
        torch.autograd.set_detect_anomaly(True)

    amp_enabled = (DEVICE.type == "cuda") and (not getattr(args, "no_amp", False))
    print(f"Model is being trained on: {DEVICE}")
    print(
        "Training config: "
        f"epochs={args.epochs}, batch_size={args.batch_size}, lr={args.lr}, "
        f"accum_steps={args.accum_steps}, amp={amp_enabled}"
    )
    run_name = _build_run_name(args)
    print(f"Run name: {run_name}")

    _validate_data_dirs(args.train_audio_dir, args.train_video_dir)
    _validate_data_dirs(args.val_audio_dir, args.val_video_dir)

    print("Loading training data...")
    train_dataset = MultimodalData(audio_dir=args.train_audio_dir, video_dir=args.train_video_dir, split="train")
    print("Loading validation data...")
    val_dataset = MultimodalData(audio_dir=args.val_audio_dir, video_dir=args.val_video_dir, split="val")
    #why ts aint working T.T

    _describe_split(train_dataset, "train")
    _describe_split(val_dataset, "val")

    pin_memory = DEVICE.type == "cuda"
    persistent_workers = args.num_workers > 0

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        collate_fn=collate_fn,
        shuffle=True,
        pin_memory=pin_memory,
        drop_last=args.drop_last,
        num_workers=args.num_workers,
        persistent_workers=persistent_workers,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        collate_fn=collate_fn,
        shuffle=False,
        pin_memory=pin_memory,
        drop_last=False,
        num_workers=args.num_workers,
        persistent_workers=persistent_workers,
    )

    if len(train_loader) == 0:
        raise RuntimeError("Training DataLoader has zero batches. Check dataset size and batch/drop_last settings.")
    if len(val_loader) == 0:
        raise RuntimeError("Validation DataLoader has zero batches. Check dataset split and batch size.")

    model = FusionModel(
        num_classes=8,
        use_wo_mask=args.use_mask,
        mask_path=args.mask_path if args.use_mask else None,
        freeze_audio_cnn=args.freeze_audio_cnn,
        freeze_audio_layers=args.freeze_audio_layers,
        freeze_video_layers=args.freeze_video_layers,
        gradient_checkpointing=args.gradient_checkpointing,
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    scheduler = None
    if args.lr_scheduler == "step":
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=args.step_size, gamma=args.gamma)
    elif args.lr_scheduler == "cosine":
        t_max = args.T_max if args.T_max is not None else args.epochs
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t_max)
    elif args.lr_scheduler == "reduce_on_plateau":
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=args.factor,
            patience=args.patience,
            min_lr=args.min_lr,
        )

    scaler = GradScaler(device=DEVICE.type, enabled=amp_enabled)

    start_epoch = 0
    best_val_acc = float("-inf")
    if args.load_path:
        loaded_epoch, loaded_best = _load_checkpoint(
            model=model,
            optimizer=optimizer,
            load_path=args.load_path,
            resume_optimizer=args.resume_optimizer,
            scheduler=scheduler,
        )
        best_val_acc = max(best_val_acc, loaded_best)
        if args.resume_training:
            start_epoch = loaded_epoch

    wandb_enabled = False
    try:
        wandb_enabled = _init_wandb(args, run_name=run_name)

        print("Beginning training loop...")
        final_epoch = start_epoch
        es_enabled = args.early_stopping
        es_monitor = args.es_monitor
        es_patience = args.es_patience
        es_min_delta = args.es_min_delta
        es_best = float("inf") if es_monitor == "val_loss" else float("-inf")
        es_counter = 0

        for epoch in range(start_epoch + 1, start_epoch + args.epochs + 1):
            final_epoch = epoch

            train_metrics = train_one_epoch(
                model=model,
                loader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                scaler=scaler,
                amp_enabled=amp_enabled,
                epoch=epoch,
                total_epochs=start_epoch + args.epochs,
                args=args,
            )

            val_metrics = evaluate_one_epoch(
                model=model,
                loader=val_loader,
                criterion=criterion,
                amp_enabled=amp_enabled,
                epoch=epoch,
                total_epochs=start_epoch + args.epochs,
                args=args,
            )

            print(
                f"Epoch [{epoch}/{start_epoch + args.epochs}] "
                f"train_loss={train_metrics['loss']:.4f} train_acc={train_metrics['accuracy']:.4f} "
                f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.4f} "
                f"grad_norm={train_metrics['grad_norm']:.4f}"
            )

            if scheduler is not None:
                if args.lr_scheduler == "reduce_on_plateau":
                    scheduler.step(val_metrics["loss"])
                else:
                    scheduler.step()

            if wandb_enabled:
                wandb.log(
                    {
                        "epoch": epoch,
                        "train/loss": train_metrics["loss"],
                        "train/accuracy": train_metrics["accuracy"],
                        "train/grad_norm": train_metrics["grad_norm"],
                        "val/loss": val_metrics["loss"],
                        "val/accuracy": val_metrics["accuracy"],
                        "learning_rate": optimizer.param_groups[0]["lr"],
                    }
                )

            best_save_path = _resolve_best_save_path(args, run_name=run_name)
            val_acc = float(val_metrics["accuracy"])
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                if not es_enabled:
                    best_save_path.parent.mkdir(parents=True, exist_ok=True)
                    _save_checkpoint(
                        save_path=str(best_save_path),
                        epoch=epoch,
                        model=model,
                        optimizer=optimizer,
                        best_val_accuracy=best_val_acc,
                        val_accuracy=val_acc,
                        args=args,
                        scheduler=scheduler,
                    )
                    print(f"Saved best checkpoint to {best_save_path} (val_acc={val_acc:.4f})")

            if es_enabled:
                current_metric = val_metrics["loss"] if es_monitor == "val_loss" else val_acc
                improved = False
                if es_monitor == "val_loss":
                    if current_metric < es_best - es_min_delta:
                        improved = True
                else:
                    if current_metric > es_best + es_min_delta:
                        improved = True

                if improved:
                    es_best = current_metric
                    es_counter = 0
                    best_save_path.parent.mkdir(parents=True, exist_ok=True)
                    _save_checkpoint(
                        save_path=str(best_save_path),
                        epoch=epoch,
                        model=model,
                        optimizer=optimizer,
                        best_val_accuracy=best_val_acc,
                        val_accuracy=val_acc,
                        args=args,
                        scheduler=scheduler,
                    )
                    print(f"Saved best checkpoint to {best_save_path} ({es_monitor}={current_metric:.4f})")
                else:
                    es_counter += 1

                if wandb_enabled:
                    wandb.log({"early_stopping/counter": es_counter, "early_stopping/best": es_best})

                if es_counter >= es_patience:
                    print(f"Early stopping triggered (no improvement in {es_patience} epochs).")
                    break

            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()

        final_save_path = _resolve_final_save_path(args, run_name=run_name, final_epoch=final_epoch)
        final_save_path.parent.mkdir(parents=True, exist_ok=True)
        _save_checkpoint(
            save_path=str(final_save_path),
            epoch = final_epoch,
            model=model,
            optimizer=optimizer,
            best_val_accuracy=best_val_acc,
            val_accuracy=val_metrics["accuracy"],
            args=args,
            scheduler=scheduler
        )
        print(f"TRAINING COMPLETE. Saved final checkpoint to {final_save_path}")

    finally:
        if wandb_enabled:
            wandb.finish()


def main() -> None:
    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()
