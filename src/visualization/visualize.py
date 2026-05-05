import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE

# RAVDESS standard emotion mapping (0-indexed based on your Dataset class)
EMOTION_MAP = {
    0: "Neutral",
    1: "Calm",
    2: "Happy",
    3: "Sad",
    4: "Angry",
    5: "Fearful",
    6: "Disgust",
    7: "Surprised"
}

def visualize_tsne(embeddings_path: Path, labels_path: Path, output_path: Path, split: str):
    print(f"Loading {split} embeddings from {embeddings_path}...")
    
    try:
        embeddings = np.load(embeddings_path)
        labels = np.load(labels_path)
    except FileNotFoundError:
        print(f"Error: Could not find files at {embeddings_path.parent}.")
        print("Make sure your embedding extraction script has finished running!")
        return

    print(f"Loaded embeddings shape: {embeddings.shape}")
    
    print("Running t-SNE dimensionality reduction (this might take a minute)...")
    
    # Perplexity=30 is standard
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
    embeddings_2d = tsne.fit_transform(embeddings)

    # Map the integer labels (0-7) to string names for the legend
    emotion_labels = [EMOTION_MAP[int(label)] for label in labels]

    print("Generating scatter plot...")
    plt.figure(figsize=(12, 10))
    
    sns.scatterplot(
        x=embeddings_2d[:, 0],
        y=embeddings_2d[:, 1],
        hue=emotion_labels,
        palette="tab10",
        s=60,
        alpha=0.8,
        hue_order=list(EMOTION_MAP.values())
    )

    plt.title(f"Latent Space t-SNE Visualization: {split.capitalize()} Embeddings", fontsize=16, fontweight='bold')
    plt.xlabel("t-SNE Dimension 1", fontsize=12)
    plt.ylabel("t-SNE Dimension 2", fontsize=12)
    
    # Move the legend outside the plot so it doesn't cover data points
    plt.legend(title="Emotions", bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0)
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.tight_layout()

    # Save the high-resolution image
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Visualization successfully saved to: {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize extracted multimodal embeddings using t-SNE.")
    parser.add_argument("--data-dir", type=str, default="./data/interim/fusion_embeddings", help="Directory containing the .npy files")
    parser.add_argument("--split", type=str, default="train", choices=["train", "val", "test"], help="Which split to visualize")
    parser.add_argument("--output", type=str, default="tsne_visualization.png", help="Output filename for the plot")
    
    args = parser.parse_args()
    
    data_dir = Path(args.data_dir)
    emb_file = data_dir / f"{args.split}_embeddings.npy"
    lbl_file = data_dir / f"{args.split}_labels.npy"
    out_file = Path(args.output)
    
    visualize_tsne(emb_file, lbl_file, out_file, args.split)