import torch
import numpy as np
from src.models.fusion_model import FusionModel
from src.data.load_dataset import MultimodalData, collate_fn
from torch.utils.data import DataLoader
from config import DEVICE
import os
from tqdm import tqdm

def extract(model_path, output_dir='./data/interim', audio_dir='./data/processed/audio', video_dir='./data/processed/video'):
    # 1. Load the trained model
    print(f"Loading model from {model_path}...")
    model = FusionModel(num_classes=8, use_wo_mask=False)
    state_dict = torch.load(model_path, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    # 2. Setup Data
    print("Preparing datasets...")
    # Use training data for optimization (or a dedicated subset)
    train_dataset = MultimodalData(audio_dir=audio_dir, video_dir=video_dir, split='train')
    train_loader = DataLoader(train_dataset, batch_size=4, collate_fn=collate_fn, shuffle=False)
    
    val_dataset = MultimodalData(audio_dir=audio_dir, video_dir=video_dir, split='val')
    val_loader = DataLoader(val_dataset, batch_size=4, collate_fn=collate_fn, shuffle=False)

    def process_loader(loader, name):
        all_embeddings = []
        all_labels = []
        
        print(f"Extracting features for {name}...")
        with torch.no_grad():
            for batch in tqdm(loader):
                audio = batch['audio'].to(DEVICE)
                video = batch['video'].to(DEVICE)
                labels = batch['label']
                # audio_mask = batch.get('audio_mask') # if implemented
                
                # Get embeddings (before the classifier)
                embeddings = model(audio, video, return_embeddings=True)
                
                all_embeddings.append(embeddings.cpu().numpy())
                all_labels.append(labels.cpu().numpy())
        
        X = np.concatenate(all_embeddings, axis=0)
        y = np.concatenate(all_labels, axis=0)
        
        os.makedirs(output_dir, exist_ok=True)
        np.save(os.path.join(output_dir, f'{name}_embeddings.npy'), X)
        np.save(os.path.join(output_dir, f'{name}_labels.npy'), y)
        print(f"Saved {name} features: {X.shape}")

    process_loader(train_loader, 'train')
    process_loader(val_loader, 'val')

if __name__ == "__main__":
    # Ensure this matches your save path from train.py
    extract(model_path='./models/base_model.pth')
