import numpy as np
from model_utils import weight_index_to_name, layer_flat_ranges


def compute_pca(weight_matrix: np.ndarray, n_components: int = 2) -> np.ndarray:
    """
    Simple PCA without sklearn.
    weight_matrix: shape (n_clients, n_weights)
    Returns: shape (n_clients, n_components)
    """
    X = weight_matrix - weight_matrix.mean(axis=0)
    cov = np.cov(X.T)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    # Sort descending
    idx = np.argsort(eigenvalues)[::-1]
    eigenvectors = eigenvectors[:, idx]
    return X @ eigenvectors[:, :n_components]


def compute_similarity_matrix(weight_matrix: np.ndarray) -> np.ndarray:
    """
    Cosine similarity matrix.
    weight_matrix: shape (n, d)
    Returns: (n, n) similarity matrix
    """
    norms = np.linalg.norm(weight_matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1e-10, norms)
    normed = weight_matrix / norms
    return normed @ normed.T


def compute_layer_deltas(old_flat: np.ndarray, new_flat: np.ndarray) -> dict:
    """
    Per-layer L2 delta between old and new global model.
    Returns {layer_name: l2_delta}
    """
    ranges = layer_flat_ranges()
    deltas = {}
    for name, (start, end) in ranges.items():
        deltas[name] = float(np.linalg.norm(new_flat[start:end] - old_flat[start:end]))
    return deltas


def compute_top_weight_changes(old_flat: np.ndarray, new_flat: np.ndarray, top_n: int = 20) -> list:
    """
    Returns top_n weights sorted by abs(delta), each as:
    {"index": i, "name": "W1[0][3]", "old": float, "new": float, "delta": float}
    """
    diff = new_flat - old_flat
    indices = np.argsort(np.abs(diff))[::-1][:top_n]
    return [
        {
            "index": int(i),
            "name": weight_index_to_name(i),
            "old": float(old_flat[i]),
            "new": float(new_flat[i]),
            "delta": float(diff[i]),
        }
        for i in indices
    ]


def compute_model_stats(flat: np.ndarray) -> dict:
    """Summary stats for a flat weight vector."""
    return {
        "mean":   float(np.mean(flat)),
        "std":    float(np.std(flat)),
        "min":    float(np.min(flat)),
        "max":    float(np.max(flat)),
        "l2_norm": float(np.linalg.norm(flat)),
    }
