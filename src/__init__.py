"""Top-level lazy exports so lightweight submodules don't pull in torch on import."""

from __future__ import annotations

__all__ = [
    "MultimodalData",
    "collate_fn",
    "RAVDESSVideoDataset",
    "collate_video_fn",
]


def __getattr__(name: str):
    if name in __all__:
        from . import data

        return getattr(data, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
