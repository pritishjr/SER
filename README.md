# Speech Emotion Recognition (SER)

Production-oriented repository for training and evaluating **speech emotion recognition** models using:

- **Audio-only** learning (HuBERT backbone)
- **Video-only** learning (ViViT backbone + landmark-aware data pipeline)
- **Multimodal fusion** (bi-directional cross-attention over audio/video embeddings)

This project is designed for experiment reproducibility and operational reliability (argument validation, checkpointing, mixed precision, gradient clipping, early stopping, and optional Weights & Biases tracking).

---

## 1) Architecture Overview

### Audio branch
- Backbone: `facebook/hubert-base-ls960` (HuBERT)
- Input: variable-length waveform `.npy`
- Output: 768-d pooled embedding

### Video branch
- Backbone: `google/vivit-b-16x2-kinetics400` (ViViT)
- Input: video clips stored as `.npy` (common layouts normalized automatically)
- Output: 768-d pooled embedding

### Fusion branch
- Audio and video sequences are exchanged through **bi-directional cross-attention**
- Pooled features are concatenated (1536-d) and classified into emotion classes

Core implementation:
- `src/models/audio_model.py`
- `src/models/video_model.py`
- `src/models/fusion_model.py`

---

## 2) Repository Structure

- `train.py` - multimodal fusion training entrypoint
- `train_audio.py` - audio-only HuBERT training
- `train_video.py` - video-only ViViT training
- `tests/test_audio.py` - audio checkpoint evaluation (including optional SNR robustness sweeps)
- `src/data/` - dataset loaders, preprocessing, augmentation, export utilities
- `src/models/` - backbone wrappers and fusion/classification models
- `config.py` - runtime device/Hugging Face token bootstrap
- `environment.yml` / `requirements.txt` - environment definitions

---

## 3) Environment Setup

### Recommended (Conda)
```bash
conda env create -f environment.yml
conda activate iopenv
```

### Alternative (venv + pip)
```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> Note: first execution downloads HuBERT/ViViT weights from Hugging Face.

---

## 4) Runtime Configuration

Create a local `.env` file (not committed) when needed:

```env
GPU_ID=0
HF_TOKEN=your_huggingface_token
```

- `GPU_ID` sets `CUDA_VISIBLE_DEVICES` in `config.py`
- `HF_TOKEN` is optional but recommended for authenticated model downloads

Disable Weights & Biases either with CLI flags (`--no-wandb`) or:

```bash
export WANDB_MODE=disabled
```

---

## 5) Data Contract

The training stack expects preprocessed `.npy` assets under `data/processed/`.

### Filename convention
RAVDESS-style names are expected, e.g.:

`01-01-03-01-02-02-19.npy`

- field 3 (`03`) -> emotion ID
- field 7 (`19`) -> actor ID

### Split policy (actor-based)
Used across loaders:
- `actor_id <= 20` -> train
- `21 <= actor_id <= 22` -> validation
- `actor_id > 22` -> test

### Default training directories
- Audio train: `./data/processed/audio-hubert-npy`
- Audio val: `./data/processed/audio-npy`
- Video train: `./data/processed/video_augmented_vivit/video`
- Video val: `./data/processed/val_vivit_npy/video`

For video-only training, corresponding landmark directories are also required.

---

## 6) Training Workflows

### Multimodal fusion
```bash
python train.py \
  --epochs 30 \
  --batch_size 10 \
  --lr 1e-5
```

### Audio-only (HuBERT)
```bash
python train_audio.py \
  --epochs 20 \
  --batch_size 4 \
  --lr 2e-5
```

### Video-only (ViViT)
```bash
python train_video.py \
  --epochs 30 \
  --batch_size 15 \
  --lr 2e-5
```

Checkpoints are saved under `models/` (or custom paths via CLI args).

---

## 7) Evaluation

Evaluate an audio checkpoint:

```bash
python tests/test_audio.py \
  --checkpoint_path ./models/audio_hubert_best.pth \
  --split test
```

Optional SNR robustness sweep:

```bash
python tests/test_audio.py \
  --checkpoint_path ./models/audio_hubert_best.pth \
  --compare_snr_db 0 5 10 15
```

---

## 8) Engineering Notes

- Prefer `environment.yml` for reproducible setup.
- Keep secrets in environment variables or local `.env` only.
- Avoid committing large artifacts (datasets, checkpoints, caches, logs).
- For quick sanity checks, run:
  - `python -m compileall .`
  - `python src/data/load_dataset.py`

---

## 9) License

MIT License - see `LICENCE.txt`.
