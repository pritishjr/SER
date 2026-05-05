"""Evaluate a trained classification head on precomputed test embeddings.

Optionally applies a Walrus-optimizer feature mask before inference so
evaluation matches masked-head training.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


EMOTION_NAMES = [
    "Neutral",
    "Calm",
    "Happy",
    "Sad",
    "Angry",
    "Fearful",
    "Disgust",
    "Surprised",
]

NUM_CLASSES = 8


class ClassificationHead(nn.Module):
    """Simple MLP head: Linear -> GELU -> Dropout -> Linear."""

    def __init__(
        self,
        embedding_dim: int,
        hidden_dim: int,
        dropout_rate: float,
        num_classes: int = NUM_CLASSES,
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(embedding_dim, hidden_dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x


class MaskedMLPHead(nn.Module):
    """Masked MLP head used by the fusion model classifier."""

    def __init__(
        self,
        embedding_dim: int,
        hidden_dims: tuple[int, ...],
        dropout_rate: float,
        num_classes: int = NUM_CLASSES,
    ) -> None:
        super().__init__()
        self.input_dim = embedding_dim
        self.register_buffer("wo_mask", torch.ones(embedding_dim, dtype=torch.float32))

        dims = (embedding_dim, *hidden_dims, num_classes)
        layers: list[nn.Module] = []
        for idx in range(len(dims) - 1):
            in_dim = dims[idx]
            out_dim = dims[idx + 1]
            layers.append(nn.Linear(in_dim, out_dim))
            if idx < len(dims) - 2:
                layers.append(nn.LayerNorm(out_dim))
                layers.append(nn.GELU())
                layers.append(nn.Dropout(dropout_rate))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 or x.size(-1) != self.input_dim:
            raise ValueError(
                f"Expected classifier input shape (B, {self.input_dim}), got {tuple(x.shape)}"
            )
        return self.mlp(x * self.wo_mask)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for evaluation."""
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate classification head on test embeddings and labels "
            "using sklearn metrics."
        )
    )
    parser.add_argument(
        "--embeddings_path",
        type=Path,
        default=Path("data/interim/fusion_embeddings/test_embeddings.npy"),
        help="Path to test embeddings .npy file with shape [N, embedding_dim].",
    )
    parser.add_argument(
        "--labels_path",
        type=Path,
        default=Path("data/interim/fusion_embeddings/test_labels.npy"),
        help="Path to test labels .npy file with shape [N].",
    )
    parser.add_argument(
        "--weights-path",
        type=Path,
        default=Path("models/final_30_21_8e-6_0.001.pth"),
        help="Path to saved classification-head state dict (.pth).",
    )
    parser.add_argument(
        "--embedding-dim",
        type=int,
        default=None,
        help=(
            "Embedding dimension expected by the head. "
            "If omitted, inferred from embeddings/state dict."
        ),
    )
    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=None,
        help=(
            "Hidden layer dimension. "
            "If omitted, inferred from the state dict."
        ),
    )
    parser.add_argument(
        "--dropout-rate",
        type=float,
        default=0.3,
        help="Dropout rate used while constructing the head.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="Batch size for evaluation.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="Number of DataLoader workers.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device for inference.",
    )
    parser.add_argument(
        "--cm-output-path",
        type=Path,
        default=Path("final_confusion_matrix.png"),
        help="Output path for confusion matrix image.",
    )
    parser.add_argument(
        "--use_mask",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Apply a WO feature mask to embeddings before inference.",
    )
    parser.add_argument(
        "--mask-path",
        type=Path,
        default=Path("./masks/optimal_wo_mask.npy"),
        help="Path to WO mask .npy file (used when --use-mask is enabled).",
    )
    return parser.parse_args()


def validate_paths(args: argparse.Namespace) -> None:
    """Ensure required input files exist before loading."""
    required_paths = {
        "embeddings": args.embeddings_path,
        "labels": args.labels_path,
        "weights": args.weights_path,
    }
    if args.use_mask:
        required_paths["mask"] = args.mask_path
    for name, path in required_paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing {name} file: {path}")


def resolve_device(device_arg: str) -> torch.device:
    """Resolve runtime device from CLI choice."""
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but no CUDA device is available.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_test_arrays(
    embeddings_path: Path,
    labels_path: Path,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load and validate test embeddings/labels from NumPy files."""
    embeddings = np.load(embeddings_path)
    labels = np.load(labels_path)

    if embeddings.ndim != 2:
        raise ValueError(
            f"Expected embeddings shape [N, embedding_dim], got {embeddings.shape}."
        )
    if labels.ndim != 1:
        raise ValueError(f"Expected labels shape [N], got {labels.shape}.")
    if embeddings.shape[0] != labels.shape[0]:
        raise ValueError(
            "Number of embeddings and labels must match: "
            f"{embeddings.shape[0]} != {labels.shape[0]}."
        )
    if embeddings.shape[0] == 0:
        raise ValueError("Input files contain zero samples.")
    if not np.issubdtype(labels.dtype, np.integer):
        raise TypeError("Labels must be integer encoded in the range [0, 7].")
    if np.any(labels < 0) or np.any(labels >= NUM_CLASSES):
        raise ValueError("Labels must be integer values in the range [0, 7].")
    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain NaN or infinite values.")

    embeddings_tensor = torch.from_numpy(
        np.asarray(embeddings, dtype=np.float32)
    )
    labels_tensor = torch.from_numpy(np.asarray(labels, dtype=np.int64))
    return embeddings_tensor, labels_tensor


def load_feature_mask(mask_path: Path, embedding_dim: int) -> torch.Tensor:
    """Load and validate a WO mask with shape [embedding_dim]."""
    mask = np.load(mask_path)
    if mask.ndim != 1:
        mask = np.ravel(mask)
    if int(mask.shape[0]) != embedding_dim:
        raise ValueError(
            f"Mask length mismatch: expected {embedding_dim}, got {int(mask.shape[0])}."
        )
    if not np.isfinite(mask).all():
        raise ValueError("Mask contains NaN or infinite values.")
    return torch.from_numpy(np.asarray(mask, dtype=np.float32))


def apply_feature_mask(
    embeddings: torch.Tensor, feature_mask: torch.Tensor
) -> tuple[torch.Tensor, int]:
    """Apply element-wise mask to each embedding row and return active feature count."""
    if embeddings.ndim != 2:
        raise ValueError(f"Expected embeddings with shape [N, D], got {tuple(embeddings.shape)}.")
    if feature_mask.ndim != 1:
        raise ValueError(f"Expected mask with shape [D], got {tuple(feature_mask.shape)}.")
    if embeddings.shape[1] != feature_mask.shape[0]:
        raise ValueError(
            f"Embedding/mask mismatch: D={embeddings.shape[1]} vs mask={feature_mask.shape[0]}."
        )

    masked_embeddings = embeddings * feature_mask.unsqueeze(0)
    active_features = int((feature_mask != 0).sum().item())
    return masked_embeddings, active_features


def extract_state_dict(weights_path: Path) -> dict[str, torch.Tensor]:
    """Load a raw state dict or unwrap a checkpoint dict containing one."""
    checkpoint = torch.load(weights_path, map_location="cpu")

    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint
    else:
        raise TypeError(
            "Unsupported checkpoint format. Expected a dictionary-like object."
        )

    if not isinstance(state_dict, dict) or not state_dict:
        raise ValueError("Loaded state dict is empty or invalid.")

    normalized: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        if not torch.is_tensor(value):
            continue
        clean_key = key.replace("module.", "")
        normalized[clean_key] = value

    if not normalized:
        raise ValueError("No tensor weights were found in the provided checkpoint.")
    return normalized


def normalize_simple_head_keys(
    state_dict: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor] | None:
    """Normalize key naming for the two-layer ClassificationHead."""
    expected = {"fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"}
    if expected.issubset(state_dict.keys()):
        return {
            "fc1.weight": state_dict["fc1.weight"],
            "fc1.bias": state_dict["fc1.bias"],
            "fc2.weight": state_dict["fc2.weight"],
            "fc2.bias": state_dict["fc2.bias"],
        }

    variants = [
        ("0.weight", "0.bias", "3.weight", "3.bias"),
        ("net.0.weight", "net.0.bias", "net.3.weight", "net.3.bias"),
        ("classifier.0.weight", "classifier.0.bias", "classifier.3.weight",
         "classifier.3.bias"),
        ("head.0.weight", "head.0.bias", "head.3.weight", "head.3.bias"),
    ]
    for fc1_w, fc1_b, fc2_w, fc2_b in variants:
        if {fc1_w, fc1_b, fc2_w, fc2_b}.issubset(state_dict.keys()):
            return {
                "fc1.weight": state_dict[fc1_w],
                "fc1.bias": state_dict[fc1_b],
                "fc2.weight": state_dict[fc2_w],
                "fc2.bias": state_dict[fc2_b],
            }

    return None


def normalize_masked_mlp_keys(
    state_dict: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor] | None:
    """Extract classifier-only keys for fusion checkpoints."""
    direct_has_mlp = "mlp.0.weight" in state_dict
    prefixed_has_mlp = "classifier.mlp.0.weight" in state_dict
    if not direct_has_mlp and not prefixed_has_mlp:
        return None

    normalized: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        if key == "wo_mask" or key.startswith("mlp."):
            normalized[key] = value
        elif key == "classifier.wo_mask" or key.startswith("classifier.mlp."):
            normalized[key[len("classifier."):]] = value

    if "mlp.0.weight" not in normalized:
        return None
    return normalized


def normalize_head_state(
    state_dict: dict[str, torch.Tensor],
) -> tuple[str, dict[str, torch.Tensor]]:
    """Normalize keys and detect supported head architecture."""
    simple_state = normalize_simple_head_keys(state_dict)
    if simple_state is not None:
        return "simple", simple_state

    masked_mlp_state = normalize_masked_mlp_keys(state_dict)
    if masked_mlp_state is not None:
        return "masked_mlp", masked_mlp_state

    raise KeyError(
        "Could not find supported classifier parameters. Supported formats are "
        "{fc1.weight, fc1.bias, fc2.weight, fc2.bias}, equivalent sequential "
        "two-layer keys ({0.weight, 0.bias, 3.weight, 3.bias}), or fusion "
        "classifier keys ({classifier.mlp.*} / {mlp.*})."
    )


def infer_simple_model_dims(
    normalized_head_state: dict[str, torch.Tensor],
    data_embedding_dim: int,
    cli_embedding_dim: int | None,
    cli_hidden_dim: int | None,
) -> tuple[int, int]:
    """Infer model dimensions from data/state dict and validate overrides."""
    fc1_weight = normalized_head_state["fc1.weight"]
    fc2_weight = normalized_head_state["fc2.weight"]

    inferred_hidden_dim = int(fc1_weight.shape[0])
    inferred_embedding_dim = int(fc1_weight.shape[1])
    inferred_output_dim = int(fc2_weight.shape[0])
    inferred_fc2_in_dim = int(fc2_weight.shape[1])

    if inferred_output_dim != NUM_CLASSES:
        raise ValueError(
            f"Final layer output dim must be {NUM_CLASSES}, got {inferred_output_dim}."
        )
    if inferred_fc2_in_dim != inferred_hidden_dim:
        raise ValueError(
            "Inconsistent head dimensions between first and second linear layers."
        )

    embedding_dim = cli_embedding_dim or inferred_embedding_dim
    hidden_dim = cli_hidden_dim or inferred_hidden_dim

    if embedding_dim != data_embedding_dim:
        raise ValueError(
            f"Embedding dimension mismatch: embeddings have {data_embedding_dim}, "
            f"but requested model uses {embedding_dim}."
        )
    if embedding_dim != inferred_embedding_dim:
        raise ValueError(
            f"Embedding dimension mismatch with checkpoint: checkpoint expects "
            f"{inferred_embedding_dim}, but requested {embedding_dim}."
        )
    if hidden_dim != inferred_hidden_dim:
        raise ValueError(
            f"Hidden dimension mismatch with checkpoint: checkpoint expects "
            f"{inferred_hidden_dim}, but requested {hidden_dim}."
        )

    return embedding_dim, hidden_dim


def infer_masked_mlp_dims(
    masked_mlp_state: dict[str, torch.Tensor],
    data_embedding_dim: int,
    cli_embedding_dim: int | None,
    cli_hidden_dim: int | None,
) -> tuple[int, tuple[int, ...]]:
    """Infer dimensions for fusion-style masked MLP classifier."""
    linear_layers: list[tuple[int, torch.Tensor]] = []
    for key, weight in masked_mlp_state.items():
        if not key.startswith("mlp.") or not key.endswith(".weight"):
            continue
        if weight.ndim != 2:
            continue
        parts = key.split(".")
        if len(parts) != 3:
            continue
        try:
            layer_idx = int(parts[1])
        except ValueError:
            continue
        linear_layers.append((layer_idx, weight))

    if len(linear_layers) < 2:
        raise ValueError("Fusion classifier checkpoint does not contain enough linear layers.")

    linear_layers.sort(key=lambda item: item[0])
    inferred_embedding_dim = int(linear_layers[0][1].shape[1])
    inferred_hidden_dims = tuple(int(weight.shape[0]) for _, weight in linear_layers[:-1])
    inferred_output_dim = int(linear_layers[-1][1].shape[0])

    for idx in range(len(linear_layers) - 1):
        current_out = int(linear_layers[idx][1].shape[0])
        next_in = int(linear_layers[idx + 1][1].shape[1])
        if current_out != next_in:
            raise ValueError("Inconsistent fusion classifier dimensions across linear layers.")

    if inferred_output_dim != NUM_CLASSES:
        raise ValueError(
            f"Final layer output dim must be {NUM_CLASSES}, got {inferred_output_dim}."
        )

    embedding_dim = cli_embedding_dim or inferred_embedding_dim
    if embedding_dim != data_embedding_dim:
        raise ValueError(
            f"Embedding dimension mismatch: embeddings have {data_embedding_dim}, "
            f"but requested model uses {embedding_dim}."
        )
    if embedding_dim != inferred_embedding_dim:
        raise ValueError(
            f"Embedding dimension mismatch with checkpoint: checkpoint expects "
            f"{inferred_embedding_dim}, but requested {embedding_dim}."
        )

    if cli_hidden_dim is not None:
        if len(inferred_hidden_dims) != 1:
            raise ValueError(
                "--hidden-dim override is only supported for two-layer heads. "
                "Omit it for fusion checkpoints and let dimensions be inferred."
            )
        if cli_hidden_dim != inferred_hidden_dims[0]:
            raise ValueError(
                f"Hidden dimension mismatch with checkpoint: checkpoint expects "
                f"{inferred_hidden_dims[0]}, but requested {cli_hidden_dim}."
            )

    return embedding_dim, inferred_hidden_dims


@torch.inference_mode()
def run_inference(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Run forward passes and return logits, probabilities, predictions, latency."""
    model.eval()
    all_logits: list[np.ndarray] = []
    all_probabilities: list[np.ndarray] = []
    all_predictions: list[np.ndarray] = []

    total_forward_seconds = 0.0
    total_samples = 0

    for batch_embeddings, _ in dataloader:
        batch_embeddings = batch_embeddings.to(device, non_blocking=True)

        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        batch_logits = model(batch_embeddings)
        if device.type == "cuda":
            torch.cuda.synchronize()
        total_forward_seconds += time.perf_counter() - start

        batch_probabilities = torch.softmax(batch_logits, dim=1)
        batch_predictions = torch.argmax(batch_probabilities, dim=1)

        all_logits.append(batch_logits.cpu().numpy())
        all_probabilities.append(batch_probabilities.cpu().numpy())
        all_predictions.append(batch_predictions.cpu().numpy())
        total_samples += int(batch_embeddings.shape[0])

    if total_samples == 0:
        raise RuntimeError("No samples were processed during inference.")

    logits = np.concatenate(all_logits, axis=0)
    probabilities = np.concatenate(all_probabilities, axis=0)
    predictions = np.concatenate(all_predictions, axis=0)
    avg_latency_ms = (total_forward_seconds / total_samples) * 1000.0
    return logits, probabilities, predictions, avg_latency_ms


def save_confusion_matrix_plot(cm: np.ndarray, output_path: Path) -> None:
    """Render and save confusion matrix as a seaborn heatmap."""
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError as exc:
        raise ImportError(
            "matplotlib and seaborn are required to save the confusion matrix. "
            "Install them with: pip install matplotlib seaborn"
        ) from exc

    output_path.parent.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(10, 8))
    axis = sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=EMOTION_NAMES,
        yticklabels=EMOTION_NAMES,
        linewidths=0.5,
        linecolor="white",
        cbar=True,
    )
    axis.set_title("Confusion Matrix - Emotion Classification", fontsize=14)
    axis.set_xlabel("Predicted Label")
    axis.set_ylabel("True Label")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def main() -> None:
    """Entry point for model evaluation."""
    args = parse_args()
    try:
        from sklearn.metrics import (
            classification_report,
            confusion_matrix,
            f1_score,
            precision_score,
            recall_score,
        )
    except ImportError as exc:
        raise ImportError(
            "scikit-learn is required for evaluation metrics. "
            "Install it with: pip install scikit-learn"
        ) from exc

    validate_paths(args)

    if args.batch_size <= 0:
        raise ValueError("--batch-size must be a positive integer.")
    if args.num_workers < 0:
        raise ValueError("--num-workers must be >= 0.")
    if not 0.0 <= args.dropout_rate < 1.0:
        raise ValueError("--dropout-rate must be in the range [0.0, 1.0).")

    device = resolve_device(args.device)
    print(f"Using device: {device}")

    embeddings_tensor, labels_tensor = load_test_arrays(
        args.embeddings_path,
        args.labels_path,
    )
    if args.use_mask:
        feature_mask = load_feature_mask(
            mask_path=args.mask_path,
            embedding_dim=int(embeddings_tensor.shape[1]),
        )
        embeddings_tensor, active_features = apply_feature_mask(
            embeddings=embeddings_tensor,
            feature_mask=feature_mask,
        )
        print(f"Applied WO mask: {active_features}/{embeddings_tensor.shape[1]} active features.")

    raw_state = extract_state_dict(args.weights_path)
    head_arch, head_state = normalize_head_state(raw_state)
    if head_arch == "simple":
        embedding_dim, hidden_dim = infer_simple_model_dims(
            normalized_head_state=head_state,
            data_embedding_dim=int(embeddings_tensor.shape[1]),
            cli_embedding_dim=args.embedding_dim,
            cli_hidden_dim=args.hidden_dim,
        )
        model: nn.Module = ClassificationHead(
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            dropout_rate=args.dropout_rate,
            num_classes=NUM_CLASSES,
        ).to(device)
        model.load_state_dict(head_state, strict=True)
    else:
        embedding_dim, hidden_dims = infer_masked_mlp_dims(
            masked_mlp_state=head_state,
            data_embedding_dim=int(embeddings_tensor.shape[1]),
            cli_embedding_dim=args.embedding_dim,
            cli_hidden_dim=args.hidden_dim,
        )
        model = MaskedMLPHead(
            embedding_dim=embedding_dim,
            hidden_dims=hidden_dims,
            dropout_rate=args.dropout_rate,
            num_classes=NUM_CLASSES,
        ).to(device)
        model.load_state_dict(head_state, strict=True)
        model.wo_mask.fill_(1.0)

    dataset = TensorDataset(embeddings_tensor, labels_tensor)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    logits, probabilities, predictions, avg_latency_ms = run_inference(
        model=model,
        dataloader=dataloader,
        device=device,
    )
    labels_np = labels_tensor.numpy()

    print("\nClassification Report:")
    print(
        classification_report(
            labels_np,
            predictions,
            labels=list(range(NUM_CLASSES)),
            target_names=EMOTION_NAMES,
            digits=4,
            zero_division=0,
        )
    )
    macro_precision = precision_score(
        labels_np,
        predictions,
        average="macro",
        zero_division=0,
    )
    macro_recall = recall_score(
        labels_np,
        predictions,
        average="macro",
        zero_division=0,
    )
    macro_f1 = f1_score(
        labels_np,
        predictions,
        average="macro",
        zero_division=0,
    )
    print(
        "Macro metrics: "
        f"Precision={macro_precision:.4f}, "
        f"Recall={macro_recall:.4f}, "
        f"F1={macro_f1:.4f}"
    )

    cm = confusion_matrix(labels_np, predictions, labels=list(range(NUM_CLASSES)))
    save_confusion_matrix_plot(cm=cm, output_path=args.cm_output_path)

    print(f"Logits shape: {logits.shape}")
    print(f"Probabilities shape: {probabilities.shape}")
    print(f"Average inference latency: {avg_latency_ms:.4f} ms per embedding")
    print(f"Saved confusion matrix to: {args.cm_output_path}")


if __name__ == "__main__":
    main()
