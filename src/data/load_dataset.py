'''
We want to load audio and video samples independently, using the same actor-wise
train/val/test split but without pairing labels across modalities.
-performing the transposing of the video-frames dimensions.
-performing data augmentation.
'''
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import numpy as np
from torch.nn.utils.rnn import pad_sequence

# import torchaudio, torchvision
import torchaudio.transforms as T_audio
import torchvision.transforms as T_video
from torchvision.transforms import v2


def _extract_actor_id(filename: str) -> int | None:
    try:
        last_part = filename.split("-")[6]
        name_without_ext = last_part.split(".")[0]
        actor_str = name_without_ext.split("_")[0]
        return int(actor_str)
    except (IndexError, ValueError):
        return None


def _extract_emotion_label(filename: str) -> int | None:
    parts = filename.split("-")
    if len(parts) < 3:
        return None
    try:
        return int(parts[2]) - 1
    except ValueError:
        return None

# def audio_augmentation(waveform, sr=16000):
    
#     if waveform.dim() == 1:
#         waveform = waveform.unsqueeze(0) #adding another dimension to match (B, 64640)
        
#     #adding bg noise:
#     if torch.rand(1).item() > 0.5:
#         noise_amp = 0.005 * torch.rand(1).item()
#         noise = torch.randn_like(waveform) * noise_amp
#         waveform = waveform + noise 
#         #not using add_noise since it is very strict with tensors.
        
#     #pitch shifting:
#     if torch.rand(1).item() > 0.5:
        
#         n_steps = torch.randint(-2,3, (1,)).item()
#         if n_steps != 0:
#             transform = T_audio.PitchShift(
#                 sample_rate=sr,
#                 n_steps=n_steps
#             )
#             waveform = transform(waveform)
    
#     return waveform.squeeze(0) #back to being 1D

# def video_augmentation():
    
#     #since we have used mediapipe to align the face mesh, we will avoid cropping so the alignment is preserved.
    
#     #color jittering:
#     col_jit = v2.ColorJitter(
#         brightness=0.2,
#         contrast=0.4,
#         saturation=0.5,
#         hue=0.05
#     )
    
#     #greyscale conversion:
#     greyscale = v2.RandomGrayscale(p=0.5)

#     #gaussian noise:
#     gauss = v2.GaussianNoise(sigma=0.1)
    
#     #composing all:
#     transformed_vid_frames = v2.Compose([
#         col_jit, 
#         greyscale, 
#         gauss,
#         v2.RandomHorizontalFlip(p=0.3), 
#         v2.Resize((224,224), antialias=True)
#     ])

#     return transformed_vid_frames    
    
class MultimodalData(Dataset):

    def __init__(self, audio_dir, video_dir, split='train'):
        super(MultimodalData, self).__init__()

        self.audio_dir = audio_dir
        self.video_dir = video_dir
        self.split = split

        # Gather available audio and video files.
        audio_files = sorted([f for f in os.listdir(audio_dir) if f.endswith('.npy')])
        video_files = sorted([f for f in os.listdir(video_dir) if f.endswith('.npy')])

        # Split files by actor ID for audio and video independently.
        train_audio, val_audio, test_audio = [], [], []
        for fname in audio_files:
            actor_id = _extract_actor_id(fname)
            if actor_id is None:
                continue
            if actor_id <= 20:
                train_audio.append(fname)
            elif actor_id <= 22:
                val_audio.append(fname)
            else:
                test_audio.append(fname)

        train_video, val_video, test_video = [], [], []
        for fname in video_files:
            actor_id = _extract_actor_id(fname)
            if actor_id is None:
                continue
            if actor_id <= 20:
                train_video.append(fname)
            elif actor_id <= 22:
                val_video.append(fname)
            else:
                test_video.append(fname)
        
        if self.split == 'train':
            self.audio_filenames = train_audio
            self.video_filenames = train_video
        elif self.split == 'val':
            self.audio_filenames = val_audio
            self.video_filenames = val_video
        elif self.split == 'test':
            self.audio_filenames = test_audio
            self.video_filenames = test_video
        else:
            raise ValueError("Invalid Text entered. Enter one of the following: [train, val, test]")    

        # Keep `filenames` for label distribution/debugging (audio-driven labels).
        self.filenames = self.audio_filenames
        
        
        #initializing the video augmentation to apply later:
        # if self.split == 'train':
        #     self.video_transforms = video_augmentation()
        # else:
        #     self.video_transforms = v2.Compose([
        #         v2.Resize((224, 224), antialias=True)
        #     ])

    def __len__(self):
        return len(self.audio_filenames)

    def __getitem__(self, idx):
        # to get the audio(.npy) file from the data directory
        audio_filename = self.audio_filenames[idx]
        if not self.video_filenames:
            raise RuntimeError(f"No video files available for split={self.split}")
        # sample an independent video from the same actor split
        video_filename = np.random.choice(self.video_filenames)

        # loading the numpy array from the disk
        audio_path = os.path.join(self.audio_dir, audio_filename)
        video_path = os.path.join(self.video_dir, video_filename)

        # loading the file from the path
        audio_np = np.load(audio_path)
        video_np = np.load(video_path)

        # converting the audio.npy file to torch tensor (important step)
        audio_tensor = torch.from_numpy(audio_np).float()
        # if self.split == 'train':
        #     audio_tensor = audio_augmentation(audio_tensor)

        # Normalize/permute video array to (C, T, H, W).
        # Accept common layouts: (T, H, W, C), (T, C, H, W), (C, T, H, W).
        if video_np.ndim != 4:
            raise ValueError(f"Expected 4D video array, got shape {video_np.shape}")

        if video_np.shape[-1] in (1, 3):
            # (T, H, W, C) -> (C, T, H, W)
            video_np = np.transpose(video_np, (3, 0, 1, 2))
        elif video_np.shape[1] in (1, 3):
            # (T, C, H, W) -> (C, T, H, W)
            video_np = np.transpose(video_np, (1, 0, 2, 3))
        elif video_np.shape[0] in (1, 3):
            # already (C, T, H, W)
            pass
        else:
            raise ValueError(f"Unsupported video layout for shape {video_np.shape}")
        video_tensor = torch.from_numpy(video_np).float()

        # we need to normalize the pixel values in the tensor
        if video_tensor.max() > 1.0:
            video_tensor = video_tensor / 255.0
            
        #applying our video_augmentation:
        # video_tensor = self.video_transforms(video_tensor)

        # extracting the labels from the filename:
        audio_label = _extract_emotion_label(audio_filename)
        if audio_label is None:
            raise ValueError(f"Could not parse emotion label from audio filename: {audio_filename}")
        audio_label = torch.tensor(audio_label, dtype=torch.long)

        video_label = _extract_emotion_label(video_filename)
        if video_label is None:
            raise ValueError(f"Could not parse emotion label from video filename: {video_filename}")
        video_label = torch.tensor(video_label, dtype=torch.long)

        final = {
            'audio': audio_tensor,
            'video': video_tensor,
            'label': audio_label,
            'video_label': video_label,
            'filename': audio_filename,
            'video_filename': video_filename,
        }

        return final


# since our audio .npy files are not of the same dims/shape due to different lengths of recordings.
#custom collate function:
def collate_fn(batch):

    # 1. Separate the dictionary pieces
    audios = [item['audio'] for item in batch]
    videos = [item['video'] for item in batch]
    labels = [item['label'] for item in batch]
    video_labels = [item.get('video_label') for item in batch]
    filenames = [item['filename'] for item in batch]
    video_filenames = [item.get('video_filename') for item in batch]

    # 2. Pad the audio sequences with zeros (silence)
    # This automatically finds the longest audio in this specific batch and pads the rest
    padded_audios = pad_sequence(audios, batch_first=True, padding_value=0.0)

    # 3. Create the Attention Mask for HuBERT
    # 1 means "real audio", 0 means "fake padding zero"
    # Use an explicit long tensor for the mask to avoid dtype surprises later.
    attention_masks = torch.zeros((len(audios), padded_audios.shape[1]), dtype=torch.long)
    for i, audio in enumerate(audios):
        attention_masks[i, : audio.shape[0]] = 1

    # 4. Stack the rest (which are already perfectly sized)
    stacked_videos = torch.stack(videos)
    stacked_labels = torch.stack(labels)
    stacked_video_labels = None
    if all(lbl is not None for lbl in video_labels):
        stacked_video_labels = torch.stack(video_labels)

    return {
        'audio': padded_audios,
        'attention_mask': attention_masks, #imp for HuBERT
        'video': stacked_videos,
        'label': stacked_labels,
        'video_label': stacked_video_labels,
        'filename': filenames,
        'video_filename': video_filenames,
    }


def main():
    print("--- Running Dataset Sanity Check ---")
    
    # Replace these with your actual local folder paths
    test_audio_dir = './data/processed/audio-hubert-npy' 
    test_video_dir = './data/processed/video_augmented_vivit/video'
    
    try:
        # 1. Initialize the dataset
        test_dataset = MultimodalData(audio_dir=test_audio_dir, video_dir=test_video_dir, split='train')
        print(f"Successfully loaded {len(test_dataset)} files.")
        
        # 2. Initialize the DataLoader
        test_loader = DataLoader(test_dataset, batch_size=4, shuffle=True, collate_fn=collate_fn)
        
        # 3. Pull exactly one batch to check the mathematics
        for batch in test_loader:
            print("\nBatch loaded successfully! Here are the tensor shapes:")
            print(f"Audio Tensor: {batch['audio'].shape}  --> Expects (Batch, Max_Length)")
            print(f"Attention Mask: {batch['attention_mask'].shape} --> Expects (Batch, Max_Length)")
            print(f"Video Tensor: {batch['video'].shape} --> Expects (Batch, 3, 32, 224, 224)")
            print(f"Labels:       {batch['label'].shape} --> Expects (Batch,)")
            break # Stop after the first batch
            
        print(f"{len(test_loader)}")
    except Exception as e:
        print(f"\nCRITICAL ERROR in Dataset: {e}")

if __name__ == "__main__":
    main()
    