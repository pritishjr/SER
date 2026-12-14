#!/usr/bin/env python3
"""
Smoke test: load MultimodalData and run a few training steps with a FakeModel.
"""

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.load_dataset import MultimodalData, collate_fn


def make_dataloader(split, batch_size=4, num_workers=0):
    audio_dir = './data/processed/audio-npy'
    video_dir = './data/processed/video'
    ds = MultimodalData(audio_dir=audio_dir, video_dir=video_dir, split=split)
    loader = DataLoader(ds, batch_size=batch_size, collate_fn=collate_fn, shuffle=(split=='train'), num_workers=num_workers)
    return loader


class FakeModel(nn.Module):
    def __init__(self, num_classes=8):
        super().__init__()
        # audio feature: mean over time -> 1-d input
        self.audio_proj = nn.Sequential(nn.Linear(1, 128), nn.ReLU())
        # video feature: mean over spatial dims and time -> C (3) input
        self.video_proj = nn.Sequential(nn.Linear(3, 128), nn.ReLU())
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, audio, video, audio_attention_mask=None, debug=False):
        # audio: (B, T) -> mean per example
        a_feat = audio.mean(dim=1, keepdim=True)  # (B,1)
        a_feat = self.audio_proj(a_feat)

        # video: (B, C, T, H, W) -> mean over T, H, W -> (B, C)
        v = video.mean(dim=[2, 3, 4])
        v_feat = self.video_proj(v)

        combined = torch.cat([a_feat, v_feat], dim=1)
        logits = self.classifier(combined)
        return logits


def train_smoke_step(model, batch, optimizer, criterion, device):
    model.train()
    optimizer.zero_grad()
    audio = batch['audio'].to(device)
    video = batch['video'].to(device)
    attention_mask = batch['attention_mask'].to(device)
    labels = batch['label'].to(device)

    logits = model(audio, video, audio_attention_mask=attention_mask)
    loss = criterion(logits, labels)
    loss.backward()
    optimizer.step()

    preds = logits.argmax(dim=1)
    acc = (preds == labels).float().mean().item()
    return float(loss.item()), acc


@torch.no_grad()
def eval_smoke_step(model, batch, criterion, device):
    model.eval()
    audio = batch['audio'].to(device)
    video = batch['video'].to(device)
    attention_mask = batch['attention_mask'].to(device)
    labels = batch['label'].to(device)

    logits = model(audio, video, audio_attention_mask=attention_mask)
    loss = criterion(logits, labels)
    preds = logits.argmax(dim=1)
    acc = (preds == labels).float().mean().item()
    return float(loss.item()), acc


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    train_loader = make_dataloader('train', batch_size=4)
    val_loader = make_dataloader('val', batch_size=4)

    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

    model = FakeModel().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss()

    # Run two training steps and two val steps
    print("Running 2 training steps...")
    for i, batch in enumerate(train_loader, 1):
        loss, acc = train_smoke_step(model, batch, optimizer, criterion, device)
        print(f"Train step {i}: loss={loss:.4f}, acc={acc:.4f}")
        if i >= 2:
            break

    print("Running 2 validation steps...")
    for i, batch in enumerate(val_loader, 1):
        loss, acc = eval_smoke_step(model, batch, criterion, device)
        print(f"Val step {i}: loss={loss:.4f}, acc={acc:.4f}")
        if i >= 2:
            break

    print("Smoke test finished.")


if __name__ == '__main__':
    main()
