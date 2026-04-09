"""
Audio-only fine-tuning script for emotion classification.

This trains a HuBERT-based classifier on 1D waveform `.npy` files from:
    ./data/processed/audio
"""

import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import GradScaler
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from config import DEVICE
from src.data import * #imports audio_load
from src.models import * #imports HuBERT audio model

try:
    import wandb
except ImportError:
    wandb = None

#creating the arguments for parsing:
def parse_args():
    parser = argparse.ArgumentParser("Fine-tune HuBERT for audio emotion classification")

    parser.add_argument("--train_audio_dir", type=str, default="./data/processed/audio-hubert-npy", help="Directory containing augmented audio .npy files.")
    parser.add_argument("--val_audio_dir", type=str, default="./data/processed/audio-npy", help="Directory containing val audio .npy unaugmented files.")
    parser.add_argument("--test_audio_dir", type=str, default="./data/processed/audio-test", help="Test dataset (not required ideally but meh)")

    #model training hyperparameters:
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size.")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate for AdamW.")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="Weight decay.")
    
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
    
    parser.add_argument("--num_workers", type=int, default=0, help="Number of DataLoader workers.")
    parser.add_argument("--max_grad_norm", type=float, default=1.0, help="Gradient clipping max norm.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--freeze_cnn", action=argparse.BooleanOptionalAction, default=True, help="Freeze HuBERT CNN feature extractor.")
    parser.add_argument("--freeze_layers", type=int, default=8, help="Number of lower HuBERT transformer layers to freeze.")
    parser.add_argument("--dropout", type=float, default=0.3, help="Dropout used in classifier head.")
    parser.add_argument("--num_classes", type=int, default=8, help="Number of emotion classes.")
    
    # parser.add_argument("--use_augmentation", action=argparse.BooleanOptionalAction, default=False, help="Apply light waveform augmentation on training split.")
    
    parser.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=True, help="Enable Weights & Biases logging.")
    parser.add_argument("--wandb_project", type=str, default="audio-emotion-recognition", help="wandb project name.")
    parser.add_argument("--wandb_run_name", type=str, default=None, help="Optional wandb run name.")
    parser.add_argument("--save_path", type=str, default="./models/audio_hubert_final.pth", help="Path to save final checkpoint.")
    parser.add_argument("--best_save_path", type=str, default="./models/audio_hubert_best.pth", help="Path to save best validation checkpoint.")

    return parser.parse_args()

#setting the randomness seed which remains consistent.
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


#creatingg the classifier based on HuBERT feature extractor.
class HuBERTClassifier(nn.Module):
    def __init__(self, num_classes=8, freeze_cnn=True, freeze_layers=8, dropout=0.3):
        super().__init__()
        self.audio_backbone = HuBERTFeatureExtractor(
            freeze_cnn=freeze_cnn,
            freeze_layers=freeze_layers,
        )
        
        #mlp layer connecting the last layer of HuBERT.
        self.classifier = nn.Sequential(
            nn.LayerNorm(768),
            nn.Dropout(dropout),
            nn.Linear(768, 384),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(384, num_classes),
        )

    def forward(self, audio_waveforms, attention_mask=None):
        features = self.audio_backbone(audio_waveforms, attention_mask=attention_mask)
        return self.classifier(features)

#calculating metrics for each epoch.
def train_one_epoch(model, loader, criterion, optimizer, scaler, amp_enabled, max_grad_norm):
    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    progress = tqdm(loader, desc="Training", leave=False)
    for batch in progress:
        audio = batch["audio"].to(DEVICE, non_blocking=True)
        attention_mask = batch["attention_mask"].to(DEVICE, non_blocking=True)
        labels = batch["label"].to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=amp_enabled):
            logits = model(audio, attention_mask=attention_mask)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()
        predictions = torch.argmax(logits, dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

        progress.set_postfix(
            loss=f"{running_loss / (progress.n + 1):.4f}",
            acc=f"{(correct / max(total, 1)):.4f}",
        )

    return running_loss / len(loader), correct / max(total, 1)

#eval on val data per epoch.
@torch.no_grad() # DISABLE gradient calculation in validating the model (no weight updating required therefore no training.)
def evaluate(model, loader, criterion, amp_enabled):
    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    progress = tqdm(loader, desc="Validation", leave=False)
    for batch in progress:
        audio = batch["audio"].to(DEVICE, non_blocking=True)
        attention_mask = batch["attention_mask"].to(DEVICE, non_blocking=True)
        labels = batch["label"].to(DEVICE, non_blocking=True)

        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=amp_enabled):
            logits = model(audio, attention_mask=attention_mask)
            loss = criterion(logits, labels)

        running_loss += loss.item()
        predictions = torch.argmax(logits, dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

        progress.set_postfix(
            loss=f"{running_loss / (progress.n + 1):.4f}",
            acc=f"{(correct / max(total, 1)):.4f}",
        )

    return running_loss / len(loader), correct / max(total, 1)

#training the model over N epochs and saving the model.
#save: best hyyperparameters of the model on val data epoch checkpoint and final trained model (over entirety of the training data).
def train_audio_model(args):
    set_seed(args.seed)
    print(f"Training on device: {DEVICE}")

    train_dataset = AudioEmotionDataset(
        train_audio_dir=args.train_audio_dir,
        val_audio_dir=args.val_audio_dir,
        test_audio_dir=args.test_audio_dir,
        split="train",
    )
    val_dataset = AudioEmotionDataset(
        train_audio_dir=args.train_audio_dir,
        val_audio_dir=args.val_audio_dir,
        test_audio_dir=args.test_audio_dir,
        split="val",
    )

    pin_memory = DEVICE.type == "cuda"
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_audio_fn,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_audio_fn,
        pin_memory=pin_memory,
    )

    model = HuBERTClassifier(
        num_classes=args.num_classes,
        freeze_cnn=args.freeze_cnn,
        freeze_layers=args.freeze_layers,
        dropout=args.dropout,
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # Instantiate LR scheduler if requested
    scheduler = None
    if args.lr_scheduler == "step":
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=args.step_size, gamma=args.gamma)
    elif args.lr_scheduler == "cosine":
        T_max = args.T_max if args.T_max is not None else args.epochs
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=T_max)
    elif args.lr_scheduler == "reduce_on_plateau":
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=args.factor, patience=args.patience, min_lr=args.min_lr, verbose=True
        )
    
    # amp helps in compressing the dtype from float.32 to float.16 w/o loss in accuracy.
    amp_enabled = DEVICE.type == "cuda"
    scaler = GradScaler(device=DEVICE.type, enabled=amp_enabled)

    Path(args.save_path).parent.mkdir(parents=True, exist_ok=True)
    Path(args.best_save_path).parent.mkdir(parents=True, exist_ok=True)

    #logging the run into the wandb project.
    if args.wandb:
        if wandb is None:
            raise ImportError("wandb is not installed. Install it or run with --no-wandb.")
        run_name = args.wandb_run_name or f"hubert_audio_lr{args.lr}_bs{args.batch_size}"
        wandb.init(project=args.wandb_project, name=run_name, config=vars(args))

    best_val_acc = float("-inf")

    # Early stopping setup
    es_enabled = args.early_stopping
    es_monitor = args.es_monitor
    es_patience = args.es_patience
    es_min_delta = args.es_min_delta
    if es_monitor == "val_loss":
        es_best = float("inf")
    else:
        es_best = float("-inf")
    es_counter = 0
    stopped_early = False

    # track last completed epoch to correctly label final checkpoint if stopped early
    last_epoch = 0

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

        # Step LR scheduler: metric-based scheduler takes val_loss, others step per-epoch
        if scheduler is not None:
            if args.lr_scheduler == "reduce_on_plateau":
                scheduler.step(val_loss)
            else:
                scheduler.step()

        # Early stopping logic (monitor either val_loss or val_acc)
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
                stopped_early = True
                last_epoch = epoch
                break

        # update last_epoch for final save naming
        last_epoch = epoch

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

    # Construct final save path with the specified naming convention
    lr_str = str(args.lr).replace('e-0', 'e-')
    wd_str = str(args.weight_decay).replace('e-0', 'e-')
    final_save_path = f"./models/final_{args.batch_size}_{last_epoch}_{lr_str}_{wd_str}.pth"
    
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

    if args.wandb:
        wandb.finish()


def main():
    args = parse_args()
    train_audio_model(args)


if __name__ == "__main__":
    main()
