
'''
input shape:    (batch, vid_frames, channels, height, width) #channel first!
output shape:   sequence/timeline: (batch, seq length, 768)
                pooled: (batch, 768)
                
'''
from huggingface_hub import login
from config import hf_token
if hf_token:
    login(token = hf_token)

import torch
import torch.nn as nn
from transformers import VivitModel
from transformers import logging

class VideoFeatureExtractor(nn.Module):
    
    def __init__(self, pretrained_model='google/vivit-b-16x2-kinetics400', freeze_layers = 8, gradient_checkpointing=False):
        super(VideoFeatureExtractor, self).__init__()
        
        #initializing the vivit model
        self.vivit = VivitModel.from_pretrained(pretrained_model, use_safetensors=True)
        # Ensure `image_size` in config is a (height, width) tuple. Some HF configs use an int.
        img_size = getattr(self.vivit.config, "image_size", None)
        if isinstance(img_size, int):
            self.vivit.config.image_size = (img_size, img_size)
        elif isinstance(img_size, (list, tuple)):
            self.vivit.config.image_size = tuple(img_size)
        else:
            # Fallback to a reasonable default if missing
            self.vivit.config.image_size = (224, 224)
        # Optionally enable gradient checkpointing to save activation memory
        if gradient_checkpointing:
            try:
                self.vivit.gradient_checkpointing_enable()
            except Exception:
                print("Warning: ViViT model does not support gradient checkpointing on this build")
        
        #embeddings chop up the frames into tubeletes(3D)
        for param in self.vivit.embeddings.parameters():
            param.requires_grad=False #no updating/backprop the params
                
        if freeze_layers>0:
            #freezing the last 8 layers' params
            for param in self.vivit.encoder.layer[:freeze_layers].parameters():
                param.requires_grad = False
        
    def forward(self, vals):
        if vals.ndim != 5:
            raise ValueError(f"Expected 5D video tensor, got shape {tuple(vals.shape)}")

        # Hugging Face ViViT expects (B, T, C, H, W). Accept both common layouts.
        if vals.shape[2] in (1, 3):
            pixel_values = vals
        elif vals.shape[1] in (1, 3):
            pixel_values = vals.permute(0, 2, 1, 3, 4).contiguous()
        else:
            raise ValueError(
                f"Unsupported video layout for shape {tuple(vals.shape)}. "
                "Expected (B,T,C,H,W) or (B,C,T,H,W)."
            )

        #we have two outputs given for the input.
        # Resize spatial dimensions if they don't match the model's expected image size
        _, _, _, h, w = pixel_values.shape
        target_h, target_w = self.vivit.config.image_size
        if (h, w) != (target_h, target_w):
            B, T, C, H, W = pixel_values.shape
            pixel_values = pixel_values.view(B * T, C, H, W)
            pixel_values = torch.nn.functional.interpolate(
                pixel_values, size=(target_h, target_w), mode="bilinear", align_corners=False
            )
            pixel_values = pixel_values.view(B, T, C, target_h, target_w)

        outputs = self.vivit(pixel_values)
        
        #sequence/timeline: the last hidden captures this, important for the cross attention fusion of modalities.
        sequence_output = outputs.last_hidden_state
        
        #pooled
        pooled_output = outputs.pooler_output
        
        return sequence_output, pooled_output
    
def main():

    #taking only one batch, rest the same.
    # example = torch.randn(1, 32, 3, 224, 224)
    
    # #loading the vivit pretrained model:
    # logging.set_verbosity_info()
    # print("Loading the ViViT model.")
    # model = VideoFeatureExtractor(freeze_layers=8)
    
    # print("giving output for the example.")
    # seq_out , pool_out = model(example)
    
    # print(f"""
    #       Checking the shapes:
    #       input tensor shape (4D) : {example.shape}
    #       seq_out shape: {seq_out.shape}
    #       pool_out shape: {pool_out.shape}
    #       """)
    
    pass

if __name__ == "__main__":
    main()