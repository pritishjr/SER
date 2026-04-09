import os
import torch
import numpy as np
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

#initializing the dataset for the train/val/test split.
class AudioEmotionDataset(Dataset):
    def __init__(self, train_audio_dir, val_audio_dir, test_audio_dir, split="train"):
        super().__init__()

        # if not os.path.isdir(train_audio_dir):
        #     raise FileNotFoundError(f"Audio directory not found: {train_audio_dir}")
        
        # if not os.path.isdir(val_audio_dir):
        #     raise FileNotFoundError(f"Audio directory not found: {val_audio_dir}")

        self.train_audio_dir = train_audio_dir
        self.val_audio_dir = val_audio_dir
        self.test_audio_dir = test_audio_dir
        self.split = split

        #train audio dir will have augmented data.
        train_filenames = [f for f in os.listdir(train_audio_dir) if f.endswith(".npy")]
        train_set, _,_ = split_by_actor_id(train_filenames)
        #val audio dir will have unaugmented processed data.
        val_filenames = [f for f in os.listdir(val_audio_dir) if f.endswith(".npy")]
        _, val_set,_ = split_by_actor_id(val_filenames)
        #test audio dir will have the MUSAN noise corpus subjected to the clean sample for robust testing.
        test_filenames = [f for f in os.listdir(test_audio_dir) if f.endswith(".npy")]
        _,_,test_set = split_by_actor_id(test_filenames)

        #data split is done based on the actors IDs
        if split == "train":
            self.filenames = sorted(train_set)
        elif split == "val":
            self.filenames = sorted(val_set)
        elif split == "test":
            self.filenames = sorted(test_set)
        else:
            raise ValueError("split must be one of: train, val, test")

        if len(self.filenames) == 0:
            raise ValueError(f"No files found for split='{split}'")
        
    def __len__(self): #len of object is no. of files in the data split.
        return len(self.filenames)

    def __getitem__(self, idx): #index gives the label and audio waveform
        
        if self.split == "train":
            filename = self.filenames[idx]
            train_audio_path = os.path.join(self.train_audio_dir, filename)
            train_audio_np = np.load(train_audio_path)
            waveform = torch.from_numpy(train_audio_np).float().flatten()
        elif self.split == "val":
            filename = self.filenames[idx]
            val_audio_path = os.path.join(self.val_audio_dir, filename)
            val_audio_np = np.load(val_audio_path)
            waveform = torch.from_numpy(val_audio_np).float().flatten()
        else: #if split == "test"
            filename = self.filenames[idx]
            test_audio_path = os.path.join(self.test_audio_dir, filename)
            test_audio_np = np.load(test_audio_path)
            waveform = torch.from_numpy(test_audio_np).float().flatten()
            
        # if self.use_augmentation:
        #     waveform = audio_augmentation(waveform)

        label = torch.tensor(parse_label_from_filename(filename), dtype=torch.long)

        return {
            "audio": waveform,
            "label": label,
            "filename": filename,
        }

#-----------------------

#extracting the emotion labels from the filenames.
def parse_label_from_filename(filename):
    parts = filename.split("-")
    if len(parts) != 7:
        raise ValueError(f"Unexpected filename format: {filename}")
    return int(parts[2]) - 1

#extracting the actor ID (label) from the filenames.
#example file name for augmented file: 01-01-01-01-01-02-07_pitch_light.npy
def split_by_actor_id(filenames):
    train_set, val_set, test_set = [], [], []
    for fname in filenames:
        try:
            last_part = fname.split("-")[6]
            name_without_ext = last_part.split(".")[0]
            actor_str = name_without_ext.split("_")[0]
            actor_id = int(actor_str)
        except (IndexError, ValueError):
            continue

        if actor_id <= 20:
            train_set.append(fname)
        elif actor_id <= 22:
            val_set.append(fname)
        else:
            test_set.append(fname)
    return train_set, val_set, test_set

#performing "online" augmentation to the audio data.
# def audio_augmentation(waveform):
#     # Add light Gaussian noise.
#     if torch.rand(1).item() > 0.5: #50% probability
#         noise_scale = 0.003 * torch.rand(1).item()
#         waveform = waveform + torch.randn_like(waveform) * noise_scale

#     # Random gain change in dB.
#     if torch.rand(1).item() > 0.5:
#         gain_db = torch.empty(1).uniform_(-6.0, 6.0).item()
#         waveform = waveform * (10 ** (gain_db / 20.0))

#     return waveform #returns the 1D .npy waveform.


#collecting the attributes of a sample.
def collate_audio_fn(batch):
    audios = [item["audio"] for item in batch]
    labels = torch.stack([item["label"] for item in batch])
    filenames = [item["filename"] for item in batch]

    #padding it to get a constant maximum length.
    padded_audios = pad_sequence(audios, batch_first=True, padding_value=0.0)

    attention_masks = torch.zeros((len(audios), padded_audios.shape[1]), dtype=torch.long)
    for i, audio in enumerate(audios):
        attention_masks[i, : audio.shape[0]] = 1

    return {
        "audio": padded_audios,
        "attention_mask": attention_masks,
        "label": labels,
        "filename": filenames,
    }

# #quick dummy check:
# if __name__ == "__main__":

#     example = ["01-01-01-01-01-02-07_pitch_light.npy"]
#     train, val, test = split_by_actor_id(example)
    
#     print(train, val, test)
