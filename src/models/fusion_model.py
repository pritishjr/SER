"""
Bi-directional cross-attention fusion model for multimodal speech emotion recognition.

Audio and video feature sequences are exchanged through cross-attention, pooled,
concatenated (1536-d), and classified.
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from .audio_model import HuBERTFeatureExtractor
from .video_model import VideoFeatureExtractor


class WOMaskedClassifier(nn.Module):
    def __init__(
        self,
        input_dim: int = 1536,
        num_classes: int = 8,
        dropout: float = 0.4,
        hidden_dims: tuple[int, ...] = (768, 256),
    ):
        super().__init__()
        self.input_dim = input_dim

        # Defaults to all ones so masking is a no-op unless a mask is loaded.
        self.register_buffer("wo_mask", torch.ones(input_dim, dtype=torch.float32))

        dims = (input_dim, *hidden_dims, num_classes)
        layers = []
        for idx in range(len(dims) - 1):
            in_dim = dims[idx]
            out_dim = dims[idx + 1]
            layers.append(nn.Linear(in_dim, out_dim))
            if idx < len(dims) - 2:
                layers.append(nn.LayerNorm(out_dim))
                layers.append(nn.GELU())
                layers.append(nn.Dropout(dropout))
        self.mlp = nn.Sequential(*layers)

        # Initialize linear layers with small weights to reduce risk of
        # early gradient explosion when mixing pretrained and newly
        # initialized modules.
        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, mean=0.0, std=1e-3)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

    def load_optimal_mask(self, mask_path: str) -> None:
        if not os.path.exists(mask_path):
            print(f"Warning: mask path does not exist: {mask_path}. Using default all-ones mask.")
            return

        numpy_mask = np.load(mask_path)
        if numpy_mask.ndim != 1:
            numpy_mask = np.ravel(numpy_mask)

        if int(numpy_mask.shape[0]) != self.input_dim:
            raise ValueError(
                f"Mask length mismatch: expected {self.input_dim}, got {int(numpy_mask.shape[0])}"
            )

        mask_tensor = torch.from_numpy(numpy_mask).to(device=self.wo_mask.device, dtype=self.wo_mask.dtype)
        self.wo_mask.copy_(mask_tensor)

        active_features = int((mask_tensor != 0).sum().item())
        print(f"Loaded WO mask from {mask_path}. Active features: {active_features}/{self.input_dim}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 or x.size(-1) != self.input_dim:
            raise ValueError(
                f"Expected classifier input shape (B, {self.input_dim}), got {tuple(x.shape)}"
            )
        return self.mlp(x * self.wo_mask)


class FusionModel(nn.Module):
    def __init__(
        self,
        num_classes: int = 8,
        use_wo_mask: bool = False,
        mask_path: Optional[str] = None,
        freeze_audio_cnn: bool = True,
        freeze_audio_layers: int = 0,
        freeze_video_layers: int = 0,
        gradient_checkpointing: bool = False,
        attn_dropout: float = 0.1,
        classifier_dropout: float = 0.4,
    ):
        super().__init__()

        self.audio_extractor = HuBERTFeatureExtractor(
            freeze_cnn=freeze_audio_cnn,
            freeze_layers=freeze_audio_layers,
            gradient_checkpointing=gradient_checkpointing,
        )
        self.video_extractor = VideoFeatureExtractor(
            freeze_layers=freeze_video_layers,
            gradient_checkpointing=gradient_checkpointing,
        )

        self.audio_to_video_attn = nn.MultiheadAttention(
            embed_dim=768,
            num_heads=8,
            batch_first=True,
            dropout=attn_dropout,
        )
        self.video_to_audio_attn = nn.MultiheadAttention(
            embed_dim=768,
            num_heads=8,
            batch_first=True,
            dropout=attn_dropout,
        )

        self.classifier = WOMaskedClassifier(
            input_dim=1536,
            num_classes=num_classes,
            dropout=classifier_dropout,
        )

        if use_wo_mask and mask_path is not None:
            self.classifier.load_optimal_mask(mask_path)

    @staticmethod
    def _masked_mean(sequence: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        if mask is None:
            return sequence.mean(dim=1)

        mask = mask.unsqueeze(-1).to(dtype=sequence.dtype)
        summed = torch.sum(sequence * mask, dim=1)
        denom = torch.clamp(mask.sum(dim=1), min=1e-9)
        return summed / denom

    @staticmethod
    def _validate_inputs(
        audio_waveform: torch.Tensor,
        vid_frames: torch.Tensor,
        audio_attention_mask: Optional[torch.Tensor],
    ) -> None:
        if audio_waveform.ndim != 2:
            raise ValueError(f"Expected audio tensor shape (B, T), got {tuple(audio_waveform.shape)}")
        if vid_frames.ndim != 5:
            raise ValueError(f"Expected video tensor shape (B, T, C, H, W), got {tuple(vid_frames.shape)}")
        if audio_waveform.size(0) != vid_frames.size(0):
            raise ValueError(
                "Batch size mismatch between audio and video: "
                f"audio={audio_waveform.size(0)}, video={vid_frames.size(0)}"
            )

        if audio_attention_mask is not None:
            if audio_attention_mask.shape != audio_waveform.shape:
                raise ValueError(
                    "audio_attention_mask shape must match audio tensor shape. "
                    f"Expected {tuple(audio_waveform.shape)}, got {tuple(audio_attention_mask.shape)}"
                )

    @staticmethod
    def _debug_tensor(name: str, tensor: torch.Tensor) -> None:
        if tensor.is_floating_point():
            finite = bool(torch.isfinite(tensor).all().item())
            min_val = float(tensor.min().item())
            max_val = float(tensor.max().item())
            print(
                f"[FusionModel DEBUG] {name}: shape={tuple(tensor.shape)} dtype={tensor.dtype} "
                f"finite={finite} min={min_val:.4f} max={max_val:.4f}"
            )
        else:
            print(f"[FusionModel DEBUG] {name}: shape={tuple(tensor.shape)} dtype={tensor.dtype}")

    def forward(
        self,
        audio_waveform: torch.Tensor,
        vid_frames: torch.Tensor,
        audio_attention_mask: Optional[torch.Tensor] = None,
        return_embeddings: bool = False,
        debug: bool = False,
    ) -> torch.Tensor:
        self._validate_inputs(audio_waveform, vid_frames, audio_attention_mask)

        # HuBERT extractor returns feature-level audio attention mask when return_sequence=True.
        audio_seq, feature_audio_mask = self.audio_extractor(
            audio_waveform,
            attention_mask=audio_attention_mask,
            return_sequence=True,
        )
        video_seq, _ = self.video_extractor(vid_frames)

        if debug:
            self._debug_tensor("audio_seq", audio_seq)
            self._debug_tensor("video_seq", video_seq)
            if feature_audio_mask is not None:
                self._debug_tensor("feature_audio_mask", feature_audio_mask)

        key_padding_mask = None
        if feature_audio_mask is not None:
            # MultiheadAttention expects True where keys should be ignored.
            key_padding_mask = ~feature_audio_mask.bool()

        # V -> A: video queries attend over the audio sequence.
        v2a_output, _ = self.video_to_audio_attn(
            query=video_seq,
            key=audio_seq,
            value=audio_seq,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )

        # A -> V: audio queries attend over the video sequence.
        a2v_output, _ = self.audio_to_video_attn(
            query=audio_seq,
            key=video_seq,
            value=video_seq,
            need_weights=False,
        )

        v2a_pooled = v2a_output.mean(dim=1)
        a2v_pooled = self._masked_mean(a2v_output, feature_audio_mask)

        combined_vector = torch.cat((v2a_pooled, a2v_pooled), dim=1)

        if debug:
            self._debug_tensor("combined_vector", combined_vector)

        if return_embeddings:
            return combined_vector

        logits = self.classifier(combined_vector)

        if debug:
            self._debug_tensor("logits", logits)

        return logits


# Configuring function used by the local __main__ smoke-test.
def _configure_runtime_for_cpu_test() -> None:
    """
    Keep the `__main__` smoke-test from hanging on some Conda CPU stacks.

    In this repo's `iopenv`, PyTorch loads OpenMP (`libgomp`) while NumPy / BLAS uses
    an OpenBLAS build compiled with `USE_OPENMP=0` (pthreads). When BLAS gets called
    from within an OpenMP parallel region, OpenBLAS can emit:

        "Detect OpenMP Loop and this application may hang..."

    Limiting BLAS + OpenMP threads to 1 avoids nested parallelism and the warning.
    """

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
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    except Exception:
        pass


def main() -> None:
    _configure_runtime_for_cpu_test()

    # Smoke-test intentionally left commented because ViViT on CPU is expensive.
    # model = FusionModel()
    # model.eval()
    # video_dummy = torch.randn(1, 32, 3, 224, 224)
    # audio_dummy = torch.randn(1, 16000)
    # with torch.inference_mode():
    #     output = model(audio_dummy, video_dummy)
    # print(f"predictions shape: {output.shape}")


if __name__ == "__main__":
    main()
