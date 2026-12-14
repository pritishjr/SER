"""Data package with lazy torch-dependent exports."""

from __future__ import annotations

from .ravdess import EMOTION_MAP, actor_split, in_split, parse_ravdess_filename

_LAZY_EXPORTS = {
    "MultimodalData": ".load_dataset",
    "collate_fn": ".load_dataset",
    "AudioEmotionDataset": ".audio_load",
    "collate_audio_fn": ".audio_load",
    "parse_label_from_filename": ".audio_load",
    "split_by_actor_id": ".audio_load",
    "RAVDESSVideoDataset": ".video_vivit_load",
    "collate_video_fn": ".video_vivit_load",
    "VideoAugment": ".video_landmark_dataset",
}

__all__ = [
    "EMOTION_MAP",
    "actor_split",
    "in_split",
    "parse_ravdess_filename",
    *_LAZY_EXPORTS.keys(),
]


def __getattr__(name: str):
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is not None:
        from importlib import import_module

        return getattr(import_module(module_name, __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
