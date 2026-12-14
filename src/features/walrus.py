#!/usr/bin/env python3
"""Generate a WO feature mask from extracted fusion embeddings.

This script searches for a binary mask over 1536-d fusion embeddings using a
Walrus/PSO-style optimizer. The objective combines:
1. classification error on an internal holdout split
2. fraction of selected features

Use train embeddings for optimization and keep val/test strictly for model
selection/reporting to avoid leakage.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.neighbors import KNeighborsClassifier

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.ravdess import parse_ravdess_filename

NUM_CLASSES = 8
DEFAULT_TRAIN_EMBEDDINGS = "./data/interim/fusion_embeddings/train_embeddings.npy"
DEFAULT_TRAIN_LABELS = "./data/interim/fusion_embeddings/train_labels.npy"
DEFAULT_VAL_EMBEDDINGS = "./data/interim/fusion_embeddings/val_embeddings.npy"
DEFAULT_VAL_LABELS = "./data/interim/fusion_embeddings/val_labels.npy"
DEFAULT_OUTPUT_MASK = "./optimal_wo_mask.npy"
DEFAULT_REPORT_PATH = "./reports/walrus_report.json"
DEFAULT_NUM_AGENTS = 20
DEFAULT_MAX_ITER = 50
DEFAULT_ALPHA = 0.99
DEFAULT_VAL_FRACTION = 0.2
DEFAULT_KNN_NEIGHBORS = 5
DEFAULT_RANDOM_STATE = 42
DEFAULT_POSITION_BOUND = 10.0
DEFAULT_INERTIA = 0.7
DEFAULT_COGNITIVE = 1.5
DEFAULT_SOCIAL = 1.5


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Optimize a WO mask on train fusion embeddings.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--train-embeddings-path",
        type=Path,
        default=Path(DEFAULT_TRAIN_EMBEDDINGS),
        help="Path to train embeddings .npy with shape [N, D].",
    )
    parser.add_argument(
        "--train-labels-path",
        type=Path,
        default=Path(DEFAULT_TRAIN_LABELS),
        help="Path to train labels .npy with shape [N].",
    )
    parser.add_argument(
        "--train-metadata-path",
        type=Path,
        default=None,
        help="Optional train_metadata.csv for actor-grouped holdout split (auto-detected next to train embeddings if omitted).",
    )
    parser.add_argument(
        "--val-embeddings-path",
        type=Path,
        default=None,
        help="Optional external validation embeddings for post-optimization reporting.",
    )
    parser.add_argument(
        "--val-labels-path",
        type=Path,
        default=None,
        help="Optional external validation labels for post-optimization reporting.",
    )
    parser.add_argument(
        "--use-default-val",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use default val embedding paths for external reporting.",
    )
    parser.add_argument(
        "--output-mask-path",
        type=Path,
        default=Path(DEFAULT_OUTPUT_MASK),
        help="Path where the optimized binary WO mask will be saved.",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=Path(DEFAULT_REPORT_PATH),
        help="Path to save optimization metadata as JSON.",
    )
    parser.add_argument(
        "--num-agents",
        type=int,
        default=DEFAULT_NUM_AGENTS,
        help="Number of swarm agents.",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=DEFAULT_MAX_ITER,
        help="Number of optimization iterations.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=DEFAULT_ALPHA,
        help="Weight for classification error in fitness. (1-alpha) weights sparsity.",
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=DEFAULT_VAL_FRACTION,
        help="Fraction of train embeddings reserved for optimizer holdout fitness.",
    )
    parser.add_argument(
        "--knn-neighbors",
        type=int,
        default=DEFAULT_KNN_NEIGHBORS,
        help="KNN neighbors used by the fitness proxy classifier.",
    )
    parser.add_argument(
        "--position-bound",
        type=float,
        default=DEFAULT_POSITION_BOUND,
        help="Absolute bound for continuous walrus positions ([-bound, bound]).",
    )
    parser.add_argument(
        "--inertia",
        type=float,
        default=DEFAULT_INERTIA,
        help="PSO inertia coefficient.",
    )
    parser.add_argument(
        "--cognitive",
        type=float,
        default=DEFAULT_COGNITIVE,
        help="PSO cognitive coefficient (personal best pull).",
    )
    parser.add_argument(
        "--social",
        type=float,
        default=DEFAULT_SOCIAL,
        help="PSO social coefficient (global best pull).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=DEFAULT_RANDOM_STATE,
        help="Random seed for reproducibility.",
    )
    return parser.parse_args(argv)


def _load_numpy_array(path: Path, expected_ndim: int, name: str) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"{name} file not found: {path}")
    array = np.load(path)
    if array.ndim != expected_ndim:
        raise ValueError(f"{name} must be {expected_ndim}D, got shape {array.shape}.")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains NaN or infinite values.")
    return array


def load_embeddings_labels(
    embeddings_path: Path,
    labels_path: Path,
    num_classes: int = NUM_CLASSES,
) -> tuple[np.ndarray, np.ndarray]:
    embeddings = _load_numpy_array(embeddings_path, expected_ndim=2, name="Embeddings")
    labels = _load_numpy_array(labels_path, expected_ndim=1, name="Labels")

    if embeddings.shape[0] != labels.shape[0]:
        raise ValueError(
            f"Sample mismatch: embeddings={embeddings.shape[0]} vs labels={labels.shape[0]}."
        )
    if embeddings.shape[0] == 0:
        raise ValueError("Embeddings array is empty.")
    if not np.issubdtype(labels.dtype, np.integer):
        raise TypeError("Labels must be integer-encoded.")
    if np.any(labels < 0) or np.any(labels >= num_classes):
        raise ValueError(f"Labels must be in range [0, {num_classes - 1}].")

    return np.asarray(embeddings, dtype=np.float32), np.asarray(labels, dtype=np.int64)


def load_actor_groups(metadata_path: Path, expected_count: int) -> np.ndarray | None:
    if not metadata_path.is_file():
        return None
    actor_ids: list[int] = []
    with metadata_path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            fname = row.get("audio_filename") or row.get("filename") or ""
            parsed = parse_ravdess_filename(fname)
            if parsed is None:
                return None
            actor_ids.append(parsed[2])
    if len(actor_ids) != expected_count:
        return None
    return np.asarray(actor_ids, dtype=np.int64)


def resolve_external_val_paths(args: argparse.Namespace) -> tuple[Path, Path] | None:
    if args.use_default_val:
        return Path(DEFAULT_VAL_EMBEDDINGS), Path(DEFAULT_VAL_LABELS)

    if args.val_embeddings_path is None and args.val_labels_path is None:
        return None
    if args.val_embeddings_path is None or args.val_labels_path is None:
        raise ValueError("Provide both --val-embeddings-path and --val-labels-path together.")
    return args.val_embeddings_path, args.val_labels_path


class WalrusOptimizer:
    def __init__(
        self,
        dim: int,
        num_agents: int = DEFAULT_NUM_AGENTS,
        max_iter: int = DEFAULT_MAX_ITER,
        alpha: float = DEFAULT_ALPHA,
        n_neighbors: int = DEFAULT_KNN_NEIGHBORS,
        position_bound: float = DEFAULT_POSITION_BOUND,
        inertia: float = DEFAULT_INERTIA,
        cognitive: float = DEFAULT_COGNITIVE,
        social: float = DEFAULT_SOCIAL,
        random_state: int = DEFAULT_RANDOM_STATE,
    ) -> None:
        if dim <= 0:
            raise ValueError(f"dim must be > 0, got {dim}")
        if num_agents <= 0:
            raise ValueError(f"num_agents must be > 0, got {num_agents}")
        if max_iter <= 0:
            raise ValueError(f"max_iter must be > 0, got {max_iter}")
        if n_neighbors <= 0:
            raise ValueError(f"n_neighbors must be > 0, got {n_neighbors}")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        if position_bound <= 0:
            raise ValueError(f"position_bound must be > 0, got {position_bound}")

        self.dim = dim
        self.num_agents = num_agents
        self.max_iter = max_iter
        self.alpha = alpha
        self.n_neighbors = n_neighbors
        self.position_bound = position_bound
        self.inertia = inertia
        self.cognitive = cognitive
        self.social = social
        self.random_state = random_state
        self.rng = np.random.default_rng(random_state)

        self.positions = self.rng.uniform(-position_bound, position_bound, (num_agents, dim)).astype(np.float32)
        self.velocities = np.zeros((num_agents, dim), dtype=np.float32)
        self.p_best_pos = self.positions.copy()
        self.p_best_fitness = np.full(num_agents, np.inf, dtype=np.float64)

        self.g_best_pos: np.ndarray | None = None
        self.g_best_mask: np.ndarray | None = None
        self.g_best_fitness = np.inf
        self.g_best_error = 1.0
        self.g_best_feature_ratio = 1.0

        self.fitness_cache: dict[bytes, tuple[float, float, float]] = {}

    @staticmethod
    def _sigmoid_transfer(x: np.ndarray) -> np.ndarray:
        clipped = np.clip(x, -10.0, 10.0)
        return 1.0 / (1.0 + np.exp(-clipped))

    def _sample_binary_mask(self, pos: np.ndarray) -> np.ndarray:
        probs = self._sigmoid_transfer(pos)
        return (self.rng.random(self.dim) < probs).astype(np.uint8)

    @staticmethod
    def _mask_cache_key(mask: np.ndarray) -> bytes:
        return np.packbits(mask, bitorder="little").tobytes()

    def _evaluate_fitness(
        self,
        mask: np.ndarray,
        x_train: np.ndarray,
        x_val: np.ndarray,
        y_train: np.ndarray,
        y_val: np.ndarray,
    ) -> tuple[float, float, float]:
        key = self._mask_cache_key(mask)
        if key in self.fitness_cache:
            return self.fitness_cache[key]

        active_count = int(mask.sum())
        if active_count == 0:
            result = (1.0, 1.0, 0.0)
            self.fitness_cache[key] = result
            return result

        selector = mask.astype(bool)
        x_train_masked = x_train[:, selector]
        x_val_masked = x_val[:, selector]

        n_neighbors = min(self.n_neighbors, x_train_masked.shape[0])
        if n_neighbors <= 0:
            result = (1.0, 1.0, active_count / self.dim)
            self.fitness_cache[key] = result
            return result

        knn = KNeighborsClassifier(n_neighbors=n_neighbors, n_jobs=-1)
        knn.fit(x_train_masked, y_train)
        preds = knn.predict(x_val_masked)
        error_rate = 1.0 - float(accuracy_score(y_val, preds))
        feature_ratio = active_count / self.dim
        fitness = (self.alpha * error_rate) + ((1.0 - self.alpha) * feature_ratio)

        result = (fitness, error_rate, feature_ratio)
        self.fitness_cache[key] = result
        return result

    def optimize(
        self,
        embeddings: np.ndarray,
        labels: np.ndarray,
        val_fraction: float = DEFAULT_VAL_FRACTION,
        groups: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, float]]:
        if not 0.0 < val_fraction < 1.0:
            raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")

        if groups is not None and len(np.unique(groups)) >= 2:
            splitter = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=self.random_state)
            train_idx, val_idx = next(splitter.split(embeddings, labels, groups=groups))
            x_train, x_val = embeddings[train_idx], embeddings[val_idx]
            y_train, y_val = labels[train_idx], labels[val_idx]
        else:
            print(
                "Warning: train_metadata.csv not available for actor grouping; "
                "falling back to sample-level split (may leak augmented copies)."
            )
            try:
                x_train, x_val, y_train, y_val = train_test_split(
                    embeddings,
                    labels,
                    test_size=val_fraction,
                    random_state=self.random_state,
                    stratify=labels,
                )
            except ValueError as exc:
                raise ValueError(
                    "Unable to perform stratified train/holdout split for optimization. "
                    "Ensure each class has at least 2 samples."
                ) from exc

        print(
            f"Initializing Walrus optimization: agents={self.num_agents}, iterations={self.max_iter}, "
            f"dim={self.dim}, alpha={self.alpha:.3f}, val_fraction={val_fraction:.2f}"
        )

        for iteration in range(1, self.max_iter + 1):
            for agent_idx in range(self.num_agents):
                mask = self._sample_binary_mask(self.positions[agent_idx])
                fitness, error_rate, feature_ratio = self._evaluate_fitness(
                    mask=mask,
                    x_train=x_train,
                    x_val=x_val,
                    y_train=y_train,
                    y_val=y_val,
                )

                if fitness < self.p_best_fitness[agent_idx]:
                    self.p_best_fitness[agent_idx] = fitness
                    self.p_best_pos[agent_idx] = self.positions[agent_idx].copy()

                if fitness < self.g_best_fitness:
                    self.g_best_fitness = fitness
                    self.g_best_pos = self.positions[agent_idx].copy()
                    self.g_best_mask = mask.copy()
                    self.g_best_error = error_rate
                    self.g_best_feature_ratio = feature_ratio

            if self.g_best_pos is None:
                raise RuntimeError("Global best position was never initialized during optimization.")

            for agent_idx in range(self.num_agents):
                r1 = self.rng.random(self.dim, dtype=np.float32)
                r2 = self.rng.random(self.dim, dtype=np.float32)
                self.velocities[agent_idx] = (
                    (self.inertia * self.velocities[agent_idx])
                    + (self.cognitive * r1 * (self.p_best_pos[agent_idx] - self.positions[agent_idx]))
                    + (self.social * r2 * (self.g_best_pos - self.positions[agent_idx]))
                )
                self.positions[agent_idx] = np.clip(
                    self.positions[agent_idx] + self.velocities[agent_idx],
                    -self.position_bound,
                    self.position_bound,
                )

            active_features = int(self.g_best_mask.sum()) if self.g_best_mask is not None else 0
            print(
                f"Iter [{iteration}/{self.max_iter}] | "
                f"best_fitness={self.g_best_fitness:.5f} "
                f"holdout_acc={1.0 - self.g_best_error:.4f} "
                f"active={active_features}/{self.dim}"
            )

        if self.g_best_mask is None:
            raise RuntimeError("Optimization finished without a valid mask.")

        summary = {
            "best_fitness": float(self.g_best_fitness),
            "best_holdout_error": float(self.g_best_error),
            "best_holdout_accuracy": float(1.0 - self.g_best_error),
            "best_feature_ratio": float(self.g_best_feature_ratio),
            "best_active_features": int(self.g_best_mask.sum()),
            "dim": int(self.dim),
        }
        return self.g_best_mask.astype(np.uint8), summary


def evaluate_on_external_split(
    mask: np.ndarray,
    train_embeddings: np.ndarray,
    train_labels: np.ndarray,
    val_embeddings: np.ndarray,
    val_labels: np.ndarray,
    n_neighbors: int,
) -> float:
    if train_embeddings.shape[1] != val_embeddings.shape[1]:
        raise ValueError(
            f"Embedding dimension mismatch between train and val: "
            f"{train_embeddings.shape[1]} vs {val_embeddings.shape[1]}."
        )
    if train_embeddings.shape[1] != mask.shape[0]:
        raise ValueError(
            f"Mask dimension mismatch: embeddings={train_embeddings.shape[1]} vs mask={mask.shape[0]}."
        )

    selector = mask.astype(bool)
    if not selector.any():
        return 0.0

    effective_neighbors = min(n_neighbors, train_embeddings.shape[0])
    if effective_neighbors <= 0:
        return 0.0

    knn = KNeighborsClassifier(n_neighbors=effective_neighbors, n_jobs=-1)
    knn.fit(train_embeddings[:, selector], train_labels)
    preds = knn.predict(val_embeddings[:, selector])
    return float(accuracy_score(val_labels, preds))


def _save_mask(mask: np.ndarray, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, mask.astype(np.uint8))


def _save_report(payload: dict, report_path: Path) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    val_paths = resolve_external_val_paths(args)

    train_embeddings, train_labels = load_embeddings_labels(
        embeddings_path=args.train_embeddings_path,
        labels_path=args.train_labels_path,
    )

    metadata_path = args.train_metadata_path or (args.train_embeddings_path.parent / "train_metadata.csv")
    actor_groups = load_actor_groups(metadata_path, expected_count=train_embeddings.shape[0])

    optimizer = WalrusOptimizer(
        dim=int(train_embeddings.shape[1]),
        num_agents=args.num_agents,
        max_iter=args.max_iter,
        alpha=args.alpha,
        n_neighbors=args.knn_neighbors,
        position_bound=args.position_bound,
        inertia=args.inertia,
        cognitive=args.cognitive,
        social=args.social,
        random_state=args.random_state,
    )

    mask, summary = optimizer.optimize(
        embeddings=train_embeddings,
        labels=train_labels,
        val_fraction=args.val_fraction,
        groups=actor_groups,
    )

    _save_mask(mask=mask, output_path=args.output_mask_path)
    print(
        f"Saved WO mask to {args.output_mask_path} "
        f"({summary['best_active_features']}/{summary['dim']} features active)."
    )

    report: dict[str, object] = {
        "train_embeddings_path": str(args.train_embeddings_path),
        "train_labels_path": str(args.train_labels_path),
        "output_mask_path": str(args.output_mask_path),
        "num_agents": int(args.num_agents),
        "max_iter": int(args.max_iter),
        "alpha": float(args.alpha),
        "val_fraction": float(args.val_fraction),
        "knn_neighbors": int(args.knn_neighbors),
        "position_bound": float(args.position_bound),
        "inertia": float(args.inertia),
        "cognitive": float(args.cognitive),
        "social": float(args.social),
        "random_state": int(args.random_state),
        "summary": summary,
    }

    if val_paths is not None:
        val_embeddings, val_labels = load_embeddings_labels(
            embeddings_path=val_paths[0],
            labels_path=val_paths[1],
        )
        external_val_accuracy = evaluate_on_external_split(
            mask=mask,
            train_embeddings=train_embeddings,
            train_labels=train_labels,
            val_embeddings=val_embeddings,
            val_labels=val_labels,
            n_neighbors=args.knn_neighbors,
        )
        report["external_val_embeddings_path"] = str(val_paths[0])
        report["external_val_labels_path"] = str(val_paths[1])
        report["external_val_accuracy"] = float(external_val_accuracy)
        print(f"External validation accuracy (masked KNN proxy): {external_val_accuracy:.4f}")

    if args.report_path is not None:
        _save_report(payload=report, report_path=args.report_path)
        print(f"Saved optimization report: {args.report_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
