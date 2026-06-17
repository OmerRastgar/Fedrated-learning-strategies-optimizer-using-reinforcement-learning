"""
All inference strategies — applied after receiving the global model each round.

Every strategy wraps a callable with signature:
    predict(X, model_fn) -> np.ndarray  (integer class labels, shape (n,))

where model_fn(X) -> (n, n_classes) probability array.
"""

import numpy as np
from collections import deque


# ── Strategy 1: Single-sample argmax ─────────────────────────────────────────

def infer_single(X: np.ndarray, model_fn) -> np.ndarray:
    """
    Argmax of the raw softmax output.
    Fastest, lowest latency, but sensitive to noise.
    """
    return np.argmax(model_fn(X), axis=1)


# ── Strategy 2: Windowed majority vote ───────────────────────────────────────

class MajorityVoteInference:
    """
    Sliding window majority vote over the last N predictions.
    Reduces flicker at the cost of N-sample latency.
    """

    def __init__(self, window: int = 5):
        self.window  = window
        self._buffer = deque(maxlen=window)

    def reset(self):
        self._buffer.clear()

    def predict(self, X: np.ndarray, model_fn) -> np.ndarray:
        raw = np.argmax(model_fn(X), axis=1)
        results = []
        for label in raw:
            self._buffer.append(int(label))
            counts = np.bincount(list(self._buffer),
                                 minlength=int(max(self._buffer)) + 1)
            results.append(int(np.argmax(counts)))
        return np.array(results, dtype=np.int32)


# ── Strategy 3: Confidence thresholding ──────────────────────────────────────

def make_confidence_infer(threshold: float = 0.70, n_classes: int = 4):
    """
    Returns UNKNOWN_CLASS (-1) when max softmax probability < threshold.
    Avoids confidently wrong predictions during class transitions.
    """
    UNKNOWN = -1

    def infer(X: np.ndarray, model_fn) -> np.ndarray:
        probs  = model_fn(X)                     # (n, n_classes)
        conf   = probs.max(axis=1)               # (n,)
        labels = np.argmax(probs, axis=1)        # (n,)
        labels[conf < threshold] = UNKNOWN
        return labels

    return infer


# ── Strategy 4: Temporal EMA smoothing ───────────────────────────────────────

class EMAInference:
    """
    Exponential moving average over the probability vector.
    smoothed = alpha * smoothed + (1-alpha) * current_probs
    Then argmax on the smoothed vector.
    """

    def __init__(self, alpha: float = 0.8, n_classes: int = 4):
        self.alpha    = alpha
        self.n_classes = n_classes
        self._smoothed: np.ndarray | None = None

    def reset(self):
        self._smoothed = None

    def predict(self, X: np.ndarray, model_fn) -> np.ndarray:
        probs = model_fn(X)   # (n, n_classes)
        results = []
        for p in probs:
            if self._smoothed is None:
                self._smoothed = p.copy()
            else:
                self._smoothed = self.alpha * self._smoothed + (1 - self.alpha) * p
            results.append(int(np.argmax(self._smoothed)))
        return np.array(results, dtype=np.int32)


# ── Strategy 5: Distance-weighted k-NN inference ─────────────────────────────

class DistanceWeightedKNNInference:
    """
    Weights each neighbour's vote by 1/distance instead of equal votes.
    More accurate than plain majority vote near class boundaries.
    Requires the training set to be stored (used with knn training strategy).
    """

    def __init__(self, X_train: np.ndarray, y_train: np.ndarray, k: int = 5):
        self.X_train = X_train.astype(np.float32)
        self.y_train = y_train
        self.k       = k
        self.n_classes = int(y_train.max()) + 1

    def predict(self, X: np.ndarray, model_fn=None) -> np.ndarray:
        results = []
        for x in X:
            dists   = np.linalg.norm(self.X_train - x, axis=1)
            nn_idx  = np.argsort(dists)[:self.k]
            nn_dist = dists[nn_idx]
            # avoid division by zero
            weights = 1.0 / (nn_dist + 1e-9)
            votes   = np.zeros(self.n_classes)
            for w, lbl in zip(weights, self.y_train[nn_idx]):
                votes[lbl] += w
            results.append(int(np.argmax(votes)))
        return np.array(results, dtype=np.int32)


# ── Strategy 6: Adaptive EMA (variance-gated) ────────────────────────────────

class AdaptiveEMAInference:
    """
    EMA where alpha adapts based on prediction confidence.
    High confidence → alpha closer to 1.0 (trust current frame more).
    Low confidence  → alpha closer to 0.5 (rely more on history).
    Reacts quickly to clear activity changes, stays stable during noise.
    """

    def __init__(self, alpha_min: float = 0.5, alpha_max: float = 0.95, n_classes: int = 4):
        self.alpha_min  = alpha_min
        self.alpha_max  = alpha_max
        self.n_classes  = n_classes
        self._smoothed: np.ndarray | None = None

    def reset(self):
        self._smoothed = None

    def predict(self, X: np.ndarray, model_fn) -> np.ndarray:
        probs   = model_fn(X)
        results = []
        for p in probs:
            conf  = float(p.max())
            # scale alpha linearly with confidence
            alpha = self.alpha_min + (self.alpha_max - self.alpha_min) * conf
            if self._smoothed is None:
                self._smoothed = p.copy()
            else:
                self._smoothed = alpha * self._smoothed + (1 - alpha) * p
            results.append(int(np.argmax(self._smoothed)))
        return np.array(results, dtype=np.int32)


# ── Strategy 7: Top-2 margin thresholding ────────────────────────────────────

def make_margin_infer(margin: float = 0.20):
    """
    Rejects prediction when the gap between top-1 and top-2 softmax
    probability is less than `margin`. Better calibrated than raw confidence
    thresholding because it catches cases where two classes are equally likely.
    """
    UNKNOWN = -1

    def infer(X: np.ndarray, model_fn) -> np.ndarray:
        probs  = model_fn(X)
        sorted_p = np.sort(probs, axis=1)[:, ::-1]
        margins  = sorted_p[:, 0] - sorted_p[:, 1]
        labels   = np.argmax(probs, axis=1)
        labels[margins < margin] = UNKNOWN
        return labels

    return infer


# ── Evaluate all inference strategies on a dataset ───────────────────────────

def evaluate_all_inference(
    X: np.ndarray,
    y: np.ndarray,
    model_fn,
    n_classes: int = 4,
    knn_data: tuple | None = None,   # (X_train, y_train) for kNN-based strategies
) -> dict:
    """
    Run every inference strategy on (X, y) and return accuracy for each.
    model_fn(X) -> (n, n_classes) probabilities.
    knn_data: optional (X_train, y_train) needed for distance-weighted kNN.
    """
    results = {}

    # 1. single
    preds = infer_single(X, model_fn)
    results["single"] = float(np.mean(preds == y))

    # 2. majority vote windows 3, 5, 7
    for w in [3, 5, 7]:
        mv    = MajorityVoteInference(window=w)
        preds = mv.predict(X, model_fn)
        valid = preds != -1
        results[f"majority_vote_w{w}"] = float(np.mean(preds[valid] == y[valid])) if valid.any() else 0.0

    # 3. confidence thresholds 0.5, 0.7, 0.9
    for thresh in [0.5, 0.7, 0.9]:
        infer_fn = make_confidence_infer(threshold=thresh, n_classes=n_classes)
        preds    = infer_fn(X, model_fn)
        valid    = preds != -1
        coverage = float(valid.mean())
        acc      = float(np.mean(preds[valid] == y[valid])) if valid.any() else 0.0
        results[f"confidence_{thresh}"]          = acc
        results[f"confidence_{thresh}_coverage"] = coverage

    # 4. EMA alpha 0.7, 0.8, 0.9
    for alpha in [0.7, 0.8, 0.9]:
        ema   = EMAInference(alpha=alpha, n_classes=n_classes)
        preds = ema.predict(X, model_fn)
        results[f"ema_{alpha}"] = float(np.mean(preds == y))

    # 5. adaptive EMA
    aema  = AdaptiveEMAInference(n_classes=n_classes)
    preds = aema.predict(X, model_fn)
    results["adaptive_ema"] = float(np.mean(preds == y))

    # 6. top-2 margin thresholds 0.1, 0.2, 0.3
    for margin in [0.10, 0.20, 0.30]:
        infer_fn = make_margin_infer(margin=margin)
        preds    = infer_fn(X, model_fn)
        valid    = preds != -1
        coverage = float(valid.mean())
        acc      = float(np.mean(preds[valid] == y[valid])) if valid.any() else 0.0
        results[f"margin_{margin}"]          = acc
        results[f"margin_{margin}_coverage"] = coverage

    # 7. distance-weighted kNN (only when training data provided)
    if knn_data is not None:
        X_tr, y_tr = knn_data
        for k in [3, 5, 7]:
            dknn  = DistanceWeightedKNNInference(X_tr, y_tr, k=k)
            preds = dknn.predict(X)
            results[f"dist_knn_k{k}"] = float(np.mean(preds == y))

    return results


# ── registry ─────────────────────────────────────────────────────────────────

INFERENCE_DESCRIPTIONS = {
    "single"           : "Argmax of raw softmax — lowest latency, noise-sensitive",
    "majority_vote_w3" : "Sliding window majority vote (N=3) — moderate smoothing",
    "majority_vote_w5" : "Sliding window majority vote (N=5) — good stability",
    "majority_vote_w7" : "Sliding window majority vote (N=7) — high stability",
    "confidence_0.5"   : "Confidence threshold 0.50 — rejects uncertain predictions",
    "confidence_0.7"   : "Confidence threshold 0.70 — balanced rejection",
    "confidence_0.9"   : "Confidence threshold 0.90 — strict rejection",
    "ema_0.7"          : "EMA smoothing α=0.7 — faster response",
    "ema_0.8"          : "EMA smoothing α=0.8 — balanced",
    "ema_0.9"          : "EMA smoothing α=0.9 — maximum smoothness",
    "adaptive_ema"     : "Confidence-gated EMA — alpha scales with prediction certainty",
    "margin_0.1"       : "Top-2 margin threshold 0.10 — loose rejection",
    "margin_0.2"       : "Top-2 margin threshold 0.20 — balanced rejection",
    "margin_0.3"       : "Top-2 margin threshold 0.30 — strict rejection",
    "dist_knn_k3"      : "Distance-weighted kNN k=3 — inverse-distance votes",
    "dist_knn_k5"      : "Distance-weighted kNN k=5 — inverse-distance votes",
    "dist_knn_k7"      : "Distance-weighted kNN k=7 — inverse-distance votes",
}
