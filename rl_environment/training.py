"""
All local training strategies — mirrors the four ESP32 implementations.

Every strategy shares the same signature:
    train(X, y, flat_weights, config) -> (new_flat_weights, metrics_dict)

config keys used:
    lr      float
    epochs  int
    batch   int   (ignored by knn)
"""

import numpy as np
from rl_environment.model import forward, unpack, pack, cross_entropy_loss, accuracy, LAYER_SHAPES


# ── shared helpers ────────────────────────────────────────────────────────────

def _ce_grad(X: np.ndarray, y: np.ndarray, flat: np.ndarray) -> np.ndarray:
    """
    Full-batch cross-entropy gradient w.r.t. flat weights.
    Returns gradient vector of same shape as flat.
    """
    W1, b1, W2, b2, W3, b3 = unpack(flat)
    n = len(y)

    # forward
    z1   = X  @ W1 + b1
    h1   = np.maximum(0.0, z1)
    z2   = h1 @ W2 + b2
    h2   = np.maximum(0.0, z2)
    z3   = h2 @ W3 + b3
    e    = np.exp(z3 - z3.max(axis=1, keepdims=True))
    prob = e / e.sum(axis=1, keepdims=True)

    # output delta
    d3        = prob.copy()
    d3[np.arange(n), y] -= 1.0
    d3       /= n

    # layer 3
    dW3 = h2.T @ d3
    db3 = d3.sum(axis=0)

    # layer 2
    d2  = (d3 @ W3.T) * (z2 > 0)
    dW2 = h1.T @ d2
    db2 = d2.sum(axis=0)

    # layer 1
    d1  = (d2 @ W2.T) * (z1 > 0)
    dW1 = X.T @ d1
    db1 = d1.sum(axis=0)

    return pack([dW1, db1, dW2, db2, dW3, db3])


def _mini_batches(X, y, batch_size, rng):
    idx = rng.permutation(len(y))
    for start in range(0, len(y), batch_size):
        b = idx[start:start + batch_size]
        yield X[b], y[b]


# ── Strategy 1: Vanilla SGD ───────────────────────────────────────────────────

def train_sgd(
    X: np.ndarray, y: np.ndarray,
    flat: np.ndarray, config: dict,
) -> tuple[np.ndarray, dict]:
    """
    Vanilla SGD — fixed learning rate, mini-batch, no momentum.
    Matches main_sgd.cpp behaviour.
    """
    lr     = config["lr"]
    epochs = config["epochs"]
    batch  = config["batch"]
    rng    = np.random.default_rng(config.get("seed", 0))

    w = flat.copy()
    losses = []
    for _ in range(epochs):
        for Xb, yb in _mini_batches(X, y, batch, rng):
            grad = _ce_grad(Xb, yb, w)
            w   -= lr * grad
        losses.append(cross_entropy_loss(X, y, w))

    return w, {
        "final_loss": losses[-1],
        "final_acc" : accuracy(X, y, w),
        "losses"    : losses,
    }


# ── Strategy 2: Momentum SGD + LR decay ──────────────────────────────────────

def train_momentum(
    X: np.ndarray, y: np.ndarray,
    flat: np.ndarray, config: dict,
) -> tuple[np.ndarray, dict]:
    """
    Momentum SGD with LR halved every 10 epochs and shuffled batches.
    Matches main_tinyml.cpp behaviour.
    """
    lr      = config["lr"]
    epochs  = config["epochs"]
    batch   = config["batch"]
    beta    = config.get("momentum_beta", 0.9)
    rng     = np.random.default_rng(config.get("seed", 0))

    w        = flat.copy()
    velocity = np.zeros_like(w)
    losses   = []

    for ep in range(epochs):
        if ep > 0 and ep % 10 == 0:
            lr *= 0.5
        for Xb, yb in _mini_batches(X, y, batch, rng):
            grad     = _ce_grad(Xb, yb, w)
            velocity = beta * velocity - lr * grad
            w       += velocity
        losses.append(cross_entropy_loss(X, y, w))

    return w, {
        "final_loss": losses[-1],
        "final_acc" : accuracy(X, y, w),
        "losses"    : losses,
    }


# ── Strategy 3: Adam ──────────────────────────────────────────────────────────

def train_adam(
    X: np.ndarray, y: np.ndarray,
    flat: np.ndarray, config: dict,
) -> tuple[np.ndarray, dict]:
    """
    Adam optimiser with bias correction.
    Matches main_adam.cpp behaviour.
    """
    lr     = config["lr"]
    epochs = config["epochs"]
    batch  = config["batch"]
    b1     = config.get("adam_b1", 0.9)
    b2     = config.get("adam_b2", 0.999)
    eps    = config.get("adam_eps", 1e-8)
    rng    = np.random.default_rng(config.get("seed", 0))

    w  = flat.copy()
    m  = np.zeros_like(w)
    v  = np.zeros_like(w)
    t  = 0
    losses = []

    for _ in range(epochs):
        for Xb, yb in _mini_batches(X, y, batch, rng):
            t   += 1
            grad = _ce_grad(Xb, yb, w)
            m    = b1 * m + (1 - b1) * grad
            v    = b2 * v + (1 - b2) * grad ** 2
            mh   = m / (1 - b1 ** t)
            vh   = v / (1 - b2 ** t)
            w   -= lr * mh / (np.sqrt(vh) + eps)
        losses.append(cross_entropy_loss(X, y, w))

    return w, {
        "final_loss": losses[-1],
        "final_acc" : accuracy(X, y, w),
        "losses"    : losses,
    }


# ── Strategy 4: k-NN (no backprop) ───────────────────────────────────────────

class KNNModel:
    """Stored k-NN model — wraps training data for inference."""
    def __init__(self, X_train, y_train, k=5):
        self.X_train = X_train.astype(np.float32)
        self.y_train = y_train
        self.k       = k

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Returns (n, n_classes) vote fraction array."""
        n_classes = int(self.y_train.max()) + 1
        proba = np.zeros((len(X), n_classes), dtype=np.float32)
        for i, x in enumerate(X):
            dists   = np.linalg.norm(self.X_train - x, axis=1)
            nn_idx  = np.argsort(dists)[:self.k]
            nn_lbls = self.y_train[nn_idx]
            for lbl in nn_lbls:
                proba[i, lbl] += 1.0
            proba[i] /= self.k
        return proba

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)

    def centroids(self) -> np.ndarray:
        """Per-class mean — used as the FL 'weight upload' for k-NN."""
        n_classes = int(self.y_train.max()) + 1
        return np.array([
            self.X_train[self.y_train == c].mean(axis=0)
            if (self.y_train == c).any() else np.zeros(self.X_train.shape[1])
            for c in range(n_classes)
        ], dtype=np.float32).flatten()


def train_knn(
    X: np.ndarray, y: np.ndarray,
    flat: np.ndarray, config: dict,
) -> tuple[np.ndarray, dict]:
    """
    k-NN 'training' = store samples.
    Returns per-class centroids packed into a flat array for FL upload.
    Matches main_knn.cpp behaviour.
    """
    k     = config.get("knn_k", 5)
    model = KNNModel(X, y, k=k)
    acc   = float(np.mean(model.predict(X) == y))
    # pack centroids as the uploadable representation
    centroids = model.centroids()
    # pad/trim to TOTAL_WEIGHTS so the aggregation pipeline stays unchanged
    from rl_environment.model import TOTAL_WEIGHTS
    upload = np.zeros(TOTAL_WEIGHTS, dtype=np.float32)
    n = min(len(centroids), TOTAL_WEIGHTS)
    upload[:n] = centroids[:n]
    return upload, {
        "final_loss": float("nan"),
        "final_acc" : acc,
        "losses"    : [],
        "knn_model" : model,   # stored for inference
    }


# ── registry ──────────────────────────────────────────────────────────────────

def train_nesterov(
    X: np.ndarray, y: np.ndarray,
    flat: np.ndarray, config: dict,
) -> tuple[np.ndarray, dict]:
    """
    Nesterov Accelerated Gradient — lookahead gradient computed at w + beta*v
    rather than w. Converges faster than plain momentum on smooth losses.
    """
    lr    = config["lr"]
    epochs = config["epochs"]
    batch  = config["batch"]
    beta   = config.get("momentum_beta", 0.9)
    rng    = np.random.default_rng(config.get("seed", 0))

    w        = flat.copy()
    velocity = np.zeros_like(w)
    losses   = []

    for ep in range(epochs):
        if ep > 0 and ep % 10 == 0:
            lr *= 0.5
        for Xb, yb in _mini_batches(X, y, batch, rng):
            # evaluate gradient at lookahead position
            w_ahead  = w + beta * velocity
            grad     = _ce_grad(Xb, yb, w_ahead)
            velocity = beta * velocity - lr * grad
            w       += velocity
        losses.append(cross_entropy_loss(X, y, w))

    return w, {"final_loss": losses[-1], "final_acc": accuracy(X, y, w), "losses": losses}


def train_rmsprop(
    X: np.ndarray, y: np.ndarray,
    flat: np.ndarray, config: dict,
) -> tuple[np.ndarray, dict]:
    """
    RMSProp — divides LR by a running average of squared gradients.
    Good for non-stationary objectives and noisy sensor data.
    """
    lr     = config["lr"]
    epochs = config["epochs"]
    batch  = config["batch"]
    rho    = config.get("rmsprop_rho", 0.9)
    eps    = config.get("adam_eps", 1e-8)
    rng    = np.random.default_rng(config.get("seed", 0))

    w      = flat.copy()
    eg2    = np.zeros_like(w)   # running mean of squared gradients
    losses = []

    for _ in range(epochs):
        for Xb, yb in _mini_batches(X, y, batch, rng):
            grad = _ce_grad(Xb, yb, w)
            eg2  = rho * eg2 + (1 - rho) * grad ** 2
            w   -= lr * grad / (np.sqrt(eg2) + eps)
        losses.append(cross_entropy_loss(X, y, w))

    return w, {"final_loss": losses[-1], "final_acc": accuracy(X, y, w), "losses": losses}


def train_adagrad(
    X: np.ndarray, y: np.ndarray,
    flat: np.ndarray, config: dict,
) -> tuple[np.ndarray, dict]:
    """
    Adagrad — accumulates squared gradients over all time, giving large
    effective LR reduction for frequently-updated weights.
    Useful when some features are sparse (e.g., zero-crossing rate).
    """
    lr     = config["lr"]
    epochs = config["epochs"]
    batch  = config["batch"]
    eps    = config.get("adam_eps", 1e-8)
    rng    = np.random.default_rng(config.get("seed", 0))

    w      = flat.copy()
    G      = np.zeros_like(w)   # accumulated squared gradients
    losses = []

    for _ in range(epochs):
        for Xb, yb in _mini_batches(X, y, batch, rng):
            grad = _ce_grad(Xb, yb, w)
            G   += grad ** 2
            w   -= lr * grad / (np.sqrt(G) + eps)
        losses.append(cross_entropy_loss(X, y, w))

    return w, {"final_loss": losses[-1], "final_acc": accuracy(X, y, w), "losses": losses}


def train_adamw(
    X: np.ndarray, y: np.ndarray,
    flat: np.ndarray, config: dict,
) -> tuple[np.ndarray, dict]:
    """
    AdamW — Adam with decoupled weight decay.
    Weight decay is applied directly to weights, not via the gradient,
    which regularises better than L2 in the loss.
    """
    lr      = config["lr"]
    epochs  = config["epochs"]
    batch   = config["batch"]
    b1      = config.get("adam_b1", 0.9)
    b2      = config.get("adam_b2", 0.999)
    eps     = config.get("adam_eps", 1e-8)
    decay   = config.get("weight_decay", 0.01)
    rng     = np.random.default_rng(config.get("seed", 0))

    w  = flat.copy()
    m  = np.zeros_like(w)
    v  = np.zeros_like(w)
    t  = 0
    losses = []

    for _ in range(epochs):
        for Xb, yb in _mini_batches(X, y, batch, rng):
            t   += 1
            grad = _ce_grad(Xb, yb, w)
            m    = b1 * m + (1 - b1) * grad
            v    = b2 * v + (1 - b2) * grad ** 2
            mh   = m / (1 - b1 ** t)
            vh   = v / (1 - b2 ** t)
            w   -= lr * mh / (np.sqrt(vh) + eps)
            w   -= lr * decay * w   # decoupled weight decay
        losses.append(cross_entropy_loss(X, y, w))

    return w, {"final_loss": losses[-1], "final_acc": accuracy(X, y, w), "losses": losses}


# ── Strategy: Transformer (encoder-only, windowed sequence) ──────────────────

def train_transformer(
    X: np.ndarray, y: np.ndarray,
    flat: np.ndarray, config: dict,
) -> tuple[np.ndarray, dict]:
    """
    Encoder-only transformer trained on sliding windows of sensor readings.

    The flat weight vector has a *different layout* than the MLP model — it is
    the transformer's own weight space (see transformer_model.py).
    FL aggregation (FedAvg, etc.) still works because it just averages flat
    arrays element-wise; the layout doesn't matter to the aggregator.

    Uses Adam with numerical gradients (central differences) so no manual
    backprop through attention is needed — practical because the model is tiny.
    """
    from rl_environment.transformer_model import (
        TOTAL_WEIGHTS as TF_WEIGHTS,
        init_weights  as tf_init,
        make_windows, window_labels,
        cross_entropy as tf_ce,
        accuracy      as tf_acc,
        grad          as tf_grad,
        SEQ_LEN,
    )
    from rl_environment.model import TOTAL_WEIGHTS as MLP_WEIGHTS

    lr     = config.get("lr", 1e-3)
    epochs = config["epochs"]
    batch  = config["batch"]
    rng    = np.random.default_rng(config.get("seed", 0))
    b1, b2, eps = 0.9, 0.999, 1e-8

    # If the incoming flat weights are MLP-sized, start fresh (different arch)
    if len(flat) != TF_WEIGHTS:
        w = tf_init(seed=config.get("seed", 42))
    else:
        w = flat.copy()

    # Build windowed dataset
    X_win = make_windows(X, SEQ_LEN)
    y_win = window_labels(y, SEQ_LEN)

    if len(X_win) == 0:
        return w, {"final_loss": float("nan"), "final_acc": 0.0, "losses": []}

    m_adam = np.zeros_like(w)
    v_adam = np.zeros_like(w)
    t_adam = 0
    losses = []

    n_win = len(X_win)

    for _ in range(epochs):
        idx = rng.permutation(n_win)
        for start in range(0, n_win, max(1, batch // SEQ_LEN)):
            b_idx = idx[start:start + max(1, batch // SEQ_LEN)]
            Xb, yb = X_win[b_idx], y_win[b_idx]
            g = tf_grad(Xb, yb, w)
            t_adam += 1
            m_adam  = b1 * m_adam + (1 - b1) * g
            v_adam  = b2 * v_adam + (1 - b2) * g ** 2
            mh = m_adam / (1 - b1 ** t_adam)
            vh = v_adam / (1 - b2 ** t_adam)
            w -= lr * mh / (np.sqrt(vh) + eps)
        losses.append(tf_ce(X_win, y_win, w))

    # Pad/trim to MLP weight size so aggregation pipeline stays unchanged
    upload = np.zeros(MLP_WEIGHTS, dtype=np.float32)
    n = min(len(w), MLP_WEIGHTS)
    upload[:n] = w[:n]

    return upload, {
        "final_loss"      : losses[-1],
        "final_acc"       : tf_acc(X_win, y_win, w),
        "losses"          : losses,
        "transformer_w"   : w,   # full transformer weights stored for inference
    }


# ── registry ──────────────────────────────────────────────────────────────────

TRAINING_STRATEGIES = {
    "sgd"        : train_sgd,
    "momentum"   : train_momentum,
    "nesterov"   : train_nesterov,
    "rmsprop"    : train_rmsprop,
    "adagrad"    : train_adagrad,
    "adam"       : train_adam,
    "adamw"      : train_adamw,
    "knn"        : train_knn,
    "transformer": train_transformer,
}

TRAINING_DESCRIPTIONS = {
    "sgd"        : "Vanilla SGD — fixed LR, mini-batch",
    "momentum"   : "Momentum SGD + LR decay every 10 epochs + shuffle",
    "nesterov"   : "Nesterov AG — lookahead gradient, faster than momentum",
    "rmsprop"    : "RMSProp — running squared-gradient normalisation",
    "adagrad"    : "Adagrad — accumulated squared gradients, sparse-friendly",
    "adam"       : "Adam with bias correction — adaptive per-weight LR",
    "adamw"      : "AdamW — Adam + decoupled weight decay regularisation",
    "knn"        : "k-NN — no backprop, stores samples, uploads centroids",
    "transformer": "Encoder-only Transformer — windowed self-attention + Adam",
}
