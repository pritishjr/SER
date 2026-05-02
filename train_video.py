

import os
import argparse
import torch
import torch.nn as nn
import random
from pathlib import Path
from torch.utils.data import DataLoader, Dataset
from torch.nn.utils import clip_grad_norm_
import torch.optim as optim
from torch.amp import GradScaler
import numpy as np
from tqdm import tqdm

from config import DEVICE
from src.data import * 
from src.models import *

try:
    import wandb
except ImportError:
    wandb = None


def parse_args():
    parser = argparse.ArgumentParser("Fine-tune ViViT for Facial Emotion Recognition")

    # data inputs
    parser.add_argument(
        "--train_vid_dir",
        type=str,
        default='./data/processed/video_augmented_vivit/video', 
        help= "Directory for the augmented (training) video files.",
    )
    parser.add_argument(
        "--train_landmark_dir",
        type=str,
        default= "./data/processed/video_augmented_vivit/landmarks",
        help= "Directory for the augmented (training) landmark files"
    )
    parser.add_argument(
        "--val_vid_dir",
        type = str, 
        default='./data/processed/val_vivit_landmarks/video',
        help="Directory for the val video+landmark files."
    )
    parser.add_argument(
        "--val_landmarks_dir",
        type = str, 
        default='./data/processed/val_vivit_landmarks/landmarks',
        help="Directory for the val video+landmark files."
    )
    parser.add_argument(
        "--test_vid_dir",
        type = str, 
        default='./data/processed/test_vivit_landmarks/video',
        help="Directory for the test video+landmark files."
    )
    parser.add_argument(
        "--test_landmarks_dir",
        type = str, 
        default='./data/processed/test_vivit_landmarks/landmarks',
        help="Directory for the test video+landmark files."
    )
    parser.add_argument(
        "--split",
        type = str,
        default="train",
        help = "Split for the extracted files into phases. here - training."
    )
    
    #hyperparameters:
    parser.add_argument(
        "--epochs",
        type=int,
        default=30,
        help="Number of training epochs."
    )
    parser.add_argument(
        "--batch_size",
        type = int,
        default=15,
        help= "Batch size for the training."
    )
    parser.add_argument(
        "--lr",
        type=float,
        default= 2e-5,
        help="Learning Rate."
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="num-workers for the DataLoader class"
    )
    parser.add_argument(
        "--weight_decay",
        dest="weight_decay",
        type=float,
        default=1e-3,
        help="Weight decay of the AdamW optimizer."
    )
    parser.add_argument("--max_grad_norm", type=float, default=1.0, help="Gradient clipping max norm.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--freeze_layers", type=int, default=8, help="Number of lower ViViT transformer layers to freeze.")
    parser.add_argument(
        "--gradient_checkpointing",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable gradient checkpointing in the ViViT backbone.",
    )
    parser.add_argument("--dropout", type=float, default=0.3, help="Dropout used in classifier head.")
    parser.add_argument("--num_classes", type=int, default=8, help="Number of emotion classes.")
    
    #learning rate scheduler:
    parser.add_argument("--lr_scheduler", type=str, default="cosine", choices=["none", "step", "cosine", "reduce_on_plateau"], help="Learning rate scheduler to use.")
    parser.add_argument("--step_size", type=int, default=5, help="Step size (epochs) for StepLR scheduler.")
    parser.add_argument("--gamma", type=float, default=0.5, help="Gamma (multiplicative factor) for StepLR.")
    parser.add_argument("--T_max", type=int, default=None, help="T_max (in epochs) for CosineAnnealingLR. Defaults to num epochs if None.")
    parser.add_argument("--patience", type=int, default=2, help="Patience (epochs) for ReduceLROnPlateau.")
    parser.add_argument("--factor", type=float, default=0.5, help="Factor for ReduceLROnPlateau (lr *= factor).")
    parser.add_argument("--min_lr", type=float, default=1e-8, help="Minimum learning rate for ReduceLROnPlateau.")
    
    #early stopping arguments:
    parser.add_argument("--early_stopping", action=argparse.BooleanOptionalAction, default=True, help="Enable early stopping based on validation metric.")
    parser.add_argument("--es_monitor", type=str, default="val_loss", choices=["val_loss", "val_acc"], help="Which metric to monitor for early stopping.")
    parser.add_argument("--es_patience", type=int, default=5, help="Early stopping patience in epochs.")
    parser.add_argument("--es_min_delta", type=float, default=1e-4, help="Minimum change to qualify as improvement for early stopping.")
    
    
    #wandb tracking
    parser.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=True, help="Enable Weights & Biases logging.")
    parser.add_argument("--wandb_project", type=str, default="video-face-emotion-recognition", help="wandb project name.")
    parser.add_argument("--wandb_run_name", type=str, default=None, help="Optional wandb run name.")
    parser.add_argument("--save_path", type=str, default="./models/vivit/final.pth", help="Path to save final checkpoint.")
    parser.add_argument("--best_save_path", type=str, default="./models/vivit/best_model.pth", help="Path to save best validation checkpoint.")

    return parser.parse_args()

#setting the randomness seed which remains consistent.
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        
        
class ViViTClassifier(nn.Module):
    def __init__(self, num_classes=8, freeze_layers=8, gradient_checkpointing=False, dropout=0.3):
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

    def forward(self, video):
        _, pooled = self.video_backbone(video)
        return self.classifier(pooled)


def _disable_oversampling_for_eval(dataset):
    # Keep evaluation unbiased by using one pass over unique samples.
    dataset.expanded_indices = list(range(len(dataset.samples)))


def train_one_epoch(model, loader, criterion, optimizer, scaler, amp_enabled, max_grad_norm):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    progress = tqdm(loader, desc="Training", leave=False)
    for batch in progress:
        video = batch["video"].to(DEVICE, non_blocking=True)
        labels = batch["label"].to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=amp_enabled):
            logits = model(video)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()
        preds = torch.argmax(logits, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        progress.set_postfix(
            loss=f"{running_loss / (progress.n + 1):.4f}",
            acc=f"{(correct / max(total, 1)):.4f}",
        )

    return running_loss / len(loader), correct / max(total, 1)


@torch.no_grad()
def evaluate(model, loader, criterion, amp_enabled, desc="Validation"):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    progress = tqdm(loader, desc=desc, leave=False)
    for batch in progress:
        video = batch["video"].to(DEVICE, non_blocking=True)
        labels = batch["label"].to(DEVICE, non_blocking=True)

        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=amp_enabled):
            logits = model(video)
            loss = criterion(logits, labels)

        running_loss += loss.item()
        preds = torch.argmax(logits, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        progress.set_postfix(
            loss=f"{running_loss / (progress.n + 1):.4f}",
            acc=f"{(correct / max(total, 1)):.4f}",
        )

    return running_loss / len(loader), correct / max(total, 1)


def _build_loader(video_dir, landmark_dir, split, batch_size, num_workers, pin_memory, apply_augmentation, oversample, shuffle):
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
    )
    return dataset, loader


def train_video_model(args):
    set_seed(args.seed)
    print(f"Training on device: {DEVICE}")

    pin_memory = DEVICE.type == "cuda"

    train_dataset, train_loader = _build_loader(
        video_dir=args.train_vid_dir,
        landmark_dir=args.train_landmark_dir,
        split="train",
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        apply_augmentation=True,
        oversample=True,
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

    amp_enabled = DEVICE.type == "cuda"
    scaler = GradScaler(device=DEVICE.type, enabled=amp_enabled)

    Path(args.save_path).parent.mkdir(parents=True, exist_ok=True)
    Path(args.best_save_path).parent.mkdir(parents=True, exist_ok=True)

    if args.wandb:
        if wandb is None:
            raise ImportError("wandb is not installed. Install it or run with --no-wandb.")
        run_name = args.wandb_run_name or f"vivit_lr{args.lr}_bs{args.batch_size}"
        wandb.init(project=args.wandb_project, name=run_name, config=vars(args))

    best_val_acc = float("-inf")
    last_epoch = 0

    es_enabled = args.early_stopping
    es_monitor = args.es_monitor
    es_patience = args.es_patience
    es_min_delta = args.es_min_delta
    es_best = float("inf") if es_monitor == "val_loss" else float("-inf")
    es_counter = 0

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            amp_enabled=amp_enabled,
            max_grad_norm=args.max_grad_norm,
        )

        val_loss, val_acc = evaluate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            amp_enabled=amp_enabled,
            desc="Validation",
        )

        print(
            f"Epoch [{epoch}/{args.epochs}] "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

        if args.wandb:
            wandb.log(
                {
                    "epoch": epoch,
                    "train/loss": train_loss,
                    "train/accuracy": train_acc,
                    "val/loss": val_loss,
                    "val/accuracy": val_acc,
                    "learning_rate": optimizer.param_groups[0]["lr"],
                }
            )

        if scheduler is not None:
            if args.lr_scheduler == "reduce_on_plateau":
                scheduler.step(val_loss)
            else:
                scheduler.step()

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
                    "val_accuracy": val_acc,
                    "args": vars(args),
                },
                args.best_save_path,
            )
            print(f"Saved best checkpoint to {args.best_save_path} (val_acc={val_acc:.4f})")

        if es_enabled:
            current_metric = val_loss if es_monitor == "val_loss" else val_acc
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
            else:
                es_counter += 1

            if args.wandb:
                wandb.log({"early_stopping/counter": es_counter, "early_stopping/best": es_best})

            if es_counter >= es_patience:
                print(f"Early stopping triggered (no improvement in {es_patience} epochs).")
                last_epoch = epoch
                break

        last_epoch = epoch

    lr_str = str(args.lr).replace("e-0", "e-")
    wd_str = str(args.weight_decay).replace("e-0", "e-")
    final_save_path = f"./models/vivit/final_{args.batch_size}_{last_epoch}_{lr_str}_{wd_str}.pth"

    Path(final_save_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": last_epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "best_val_accuracy": best_val_acc,
            "args": vars(args),
        },
        final_save_path,
    )
    print(f"Saved final checkpoint to {final_save_path}")

    #TESTING PHASE (not here.)
    
    # if args.eval_test and Path(args.test_vid_dir).exists() and Path(args.test_landmarks_dir).exists():
    #     test_dataset, test_loader = _build_loader(
    #         video_dir=args.test_vid_dir,
    #         landmark_dir=args.test_landmarks_dir,
    #         split=args.test_split,
    #         batch_size=args.batch_size,
    #         num_workers=args.num_workers,
    #         pin_memory=pin_memory,
    #         apply_augmentation=False,
    #         oversample=False,
    #         shuffle=False,
    #     )
    #     test_loss, test_acc = evaluate(
    #         model=model,
    #         loader=test_loader,
    #         criterion=criterion,
    #         amp_enabled=amp_enabled,
    #         desc="Test",
    #     )
    #     print(f"Test metrics: loss={test_loss:.4f} acc={test_acc:.4f}")
    #     if args.wandb:
    #         wandb.log({"test/loss": test_loss, "test/accuracy": test_acc, "test/samples": len(test_dataset)})

    if args.wandb:
        wandb.finish()


def main():
    args = parse_args()
    train_video_model(args)


if __name__ == "__main__":
    main()