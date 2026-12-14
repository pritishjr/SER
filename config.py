"""Runtime device and optional Hugging Face token bootstrap."""

from __future__ import annotations

import os

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

# Set CUDA_VISIBLE_DEVICES before importing torch so PyTorch sees the selected GPU.
_gpu_id = os.getenv("GPU_ID")
if _gpu_id:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", _gpu_id)

import torch

hf_token = os.getenv("HF_TOKEN") or None
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
