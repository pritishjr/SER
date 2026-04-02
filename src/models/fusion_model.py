'''
applying bi-directional cross-attention.
takes out tokens from both the audio and video to form a 768+768 = 1536 dimensional vector.
'''

import os
import torch
import torch.nn as nn
import numpy as np

#importing the audio and video models for fusion.
from .audio_model import HuBERTFeatureExtractor
from .video_model import VideoFeatureExtractor

class WOMaskedClassifier(nn.Module):
    def __init__(self, input_dim=1536, num_classes=8):
        super(WOMaskedClassifier, self).__init__()
        # Buffer for the mask (defaults to all 1s so it does nothing initially)
        self.register_buffer('wo_mask', torch.ones(input_dim))
        
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, num_classes)
        )

    def load_optimal_mask(self, mask_path):
        #if there is a mask path then we load it in here
        if not os.path.exists(mask_path):
            print(f"Warning: mask_path {mask_path} does not exist. Using default mask.")
            return
        numpy_mask = np.load(mask_path)
        #convert it to tensor efficiently
        mask_tensor = torch.from_numpy(numpy_mask).float()
        self.wo_mask.copy_(mask_tensor) #creating a copy
        
        print(f"Loaded WO Mask! Active features: {int(mask_tensor.sum().item())}/{self.wo_mask.shape[0]}")

    def forward(self, x):
        optimized_x = x * self.wo_mask
        return self.mlp(optimized_x)

class FusionModel(nn.Module):
    def __init__(self, num_classes=8, use_wo_mask=False, mask_path=None,
                 freeze_audio_cnn=True, freeze_audio_layers=0, freeze_video_layers=0,
                 gradient_checkpointing=False, attn_dropout=0.1, classifier_dropout=0.4):
        super(FusionModel, self).__init__()
        
        # Initialize feature extractors with optional freezing and checkpointing
        self.audio_extractor = HuBERTFeatureExtractor(freeze_cnn=freeze_audio_cnn,
                                                      freeze_layers=freeze_audio_layers,
                                                      gradient_checkpointing=gradient_checkpointing)
        self.video_extractor = VideoFeatureExtractor(freeze_layers=freeze_video_layers,
                                                     gradient_checkpointing=gradient_checkpointing)
        
        #cross-attention layers
        self.audio_to_video_attn = nn.MultiheadAttention(
            embed_dim=768,
            num_heads=8,
            batch_first=True,
            dropout=attn_dropout
        )
        self.video_to_audio_attn = nn.MultiheadAttention(
            embed_dim=768,
            num_heads=8,
            batch_first=True,
            dropout=attn_dropout
        )
        #concatenated vector = 1536 dim
        self.classifier = WOMaskedClassifier(input_dim=1536, num_classes=num_classes)
        # Apply the specific dropout from constructor if desired, but WOMaskedClassifier already has 0.4 hardcoded.
        # Let's update its mlp to use the parameter instead for better flexibility.
        self.classifier.mlp[3] = nn.Dropout(classifier_dropout)
        
        if use_wo_mask and mask_path is not None:
            self.classifier.load_optimal_mask(mask_path)
            
    def forward(self, audio_waveform, vid_frames, audio_attention_mask=None, return_embeddings=False):
        
        # extracting the features from the raw data inputs.
        # We now return the full sequence for better temporal cross-attention.
        audio_seq, feat_audio_mask = self.audio_extractor(
            audio_waveform,
            attention_mask=audio_attention_mask,
            return_sequence=True
        )
        # ViViT extractor returns (sequence_output, pooled_output); we use sequence_output.
        video_seq, _ = self.video_extractor(vid_frames)
        
        # Cross-attention requires masking padding tokens to avoid attending to silence.
        # MultiheadAttention key_padding_mask: True for tokens to mask out.
        mha_key_mask = None
        if feat_audio_mask is not None:
            mha_key_mask = ~(feat_audio_mask.bool())

        # implementing the bi-directional cross-attention layers.
        # 1. Video tokens attend to Audio sequence (V -> A)
        v2a_output, _ = self.video_to_audio_attn(
            query = video_seq,
            key = audio_seq,
            value = audio_seq,
            key_padding_mask = mha_key_mask
        )        
        # 2. Audio tokens attend to Video sequence (A -> V)
        a2v_output, _ = self.audio_to_video_attn(
            query = audio_seq,
            key = video_seq,
            value = video_seq
            # Note: ViViT sequence doesn't currently provide a mask; assuming all frames are valid.
        )
        
        #pooling:
        v2a_pooled = v2a_output.mean(dim=1) #(batch, 768)
        
        # For A2V, we must pool over the audio tokens (T), respecting the mask.
        if feat_audio_mask is not None:
            mask_expanded = feat_audio_mask.unsqueeze(-1).to(a2v_output.dtype)
            sum_embeddings = torch.sum(a2v_output * mask_expanded, dim=1)
            sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            a2v_pooled = sum_embeddings / sum_mask
        else:
            a2v_pooled = a2v_output.mean(dim=1) #(batch, 768)
        
        #concatenating the two vectors: (batch, 1536)
        combined_vector = torch.cat((v2a_pooled, a2v_pooled), dim=1)
        
        if return_embeddings:
            return combined_vector
        #final output:
        logits = self.classifier(combined_vector)
        
        return logits
    
#configuring function (idk how important it is)
def _configure_runtime_for_cpu_test():
    """
    Keep the `__main__` smoke-test from hanging on some Conda CPU stacks.

    In this repo's `iopenv`, PyTorch loads OpenMP (`libgomp`) while NumPy / BLAS uses
    an OpenBLAS build compiled with `USE_OPENMP=0` (pthreads). When BLAS gets called
    from within an OpenMP parallel region, OpenBLAS can emit:

        "Detect OpenMP Loop and this application may hang..."

    Limiting BLAS + OpenMP threads to 1 avoids nested parallelism and the warning.
    """

    import os

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(limits=1)
    except Exception:
        pass

    try:
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    except Exception:
        pass


    
def main():
    _configure_runtime_for_cpu_test()

    #testing block:
    # model = FusionModel()
    # model.eval()
    
    # # Keep this small; ViViT on CPU is expensive.
    # video_dummy = torch.randn(1, 32, 3, 224, 224)
    # audio_dummy = torch.randn(1, 16000)
    
    # #predictions
    # with torch.inference_mode():
    #     output = model(audio_dummy, video_dummy)
    
    # print(f"predictions shape: {output.shape}")
    
if __name__ == "__main__":
    main()
    
