"""
Tiny 2-hidden-layer neural network: 9 → 16 → 8 → 4 (softmax).
Matches the architecture used on the ESP32 (config.py: 332 weights total).

All operations use pure NumPy — no framework dependency, runs identically
in simulation and on-device.
"""

import numpy as np

INPUT_DIM  = 9
HIDDEN1    = 16
HIDDEN2    = 8
OUTPUT_DIM = 4

LAYER_SHAPES = [
    (INPUT_DIM, HIDDEN1),
    (HIDDEN1,),
    (HIDDEN1, HIDDEN2),
    (HIDDEN2,),
    (HIDDEN2, OUTPUT_DIM),
    (OUTPUT_DIM,),
]
TOTAL_WEIGHTS = sum(int(np.prod(s)) for s in LAYER_SHAPES)  # 332


# ── weight packing / unpacking ────────────────────────────────────────────────

def init_weights(seed: int = 42) -> np.ndarray:
    """Xavier-uniform initialisation, returned as a flat 332-element array."""
    rng    = np.random.default_rng(seed)
    layers = []
    for shape in LAYER_SHAPES:
        if len(shape) == 2:
            fan_in, fan_out = shape
            limit = np.sqrt(6.0 / (fan_in + fan_out))
            layers.append(rng.uniform(-limit, limit, shape).astype(np.float32))
        else:
            layers.append(np.zeros(shape, dtype=np.float32))
    return np.concatenate([l.flatten() for l in layers])


def unpack(flat: np.ndarray) -> list[np.ndarray]:
    """Flat 332-element array → list of 6 layer arrays."""
    layers, idx = [], 0
    for shape in LAYER_SHAPES:
        size = int(np.prod(shape))
        layers.append(flat[idx:idx + size].reshape(shape))
        idx += size
    return layers


def pack(layers: list[np.ndarray]) -> np.ndarray:
    return np.concatenate([l.flatten() for l in layers]).astype(np.float32)


# ── forward pass ──────────────────────────────────────────────────────────────

def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def forward(X: np.ndarray, flat: np.ndarray) -> np.ndarray:
    """
    X   : (n, 9)  input batch
    flat: (332,)  model weights
    Returns (n, 4) softmax probabilities.
    """
    W1, b1, W2, b2, W3, b3 = unpack(flat)
    h1  = _relu(X  @ W1 + b1)
    h2  = _relu(h1 @ W2 + b2)
    out = _softmax(h2 @ W3 + b3)
    return out


def predict(X: np.ndarray, flat: np.ndarray) -> np.ndarray:
    """Returns integer class predictions (n,)."""
    return np.argmax(forward(X, flat), axis=1)


def accuracy(X: np.ndarray, y: np.ndarray, flat: np.ndarray) -> float:
    return float(np.mean(predict(X, flat) == y))


def cross_entropy_loss(X: np.ndarray, y: np.ndarray, flat: np.ndarray) -> float:
    probs = forward(X, flat)
    n     = len(y)
    return float(-np.sum(np.log(probs[np.arange(n), y] + 1e-9)) / n)
