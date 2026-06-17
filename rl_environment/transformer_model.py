"""
Tiny encoder-only Transformer for motion classification.

Architecture (pure NumPy, no framework):
  Input  : (seq_len, input_dim) — a window of sensor readings
  Encoder: N_LAYERS × (single-head self-attention + FFN)
  Output : mean-pooled representation → linear classifier → 4 classes

Weight layout (flat array, in order):
  For each layer:
    Q, K, V projection  : (D, D) each
    Q, K, V bias        : (D,)   each
    FFN W1              : (D, FFN_DIM)
    FFN b1              : (FFN_DIM,)
    FFN W2              : (FFN_DIM, D)
    FFN b2              : (D,)
    LayerNorm1 gamma/beta: (D,) each
    LayerNorm2 gamma/beta: (D,) each
  Classifier:
    W_cls               : (D, N_CLASSES)
    b_cls               : (N_CLASSES,)

All ops in float32. Suitable for FL weight averaging.
"""

import numpy as np

# ── hyper-params (kept tiny for IoT simulation) ───────────────────────────────
INPUT_DIM  = 9
D_MODEL    = 16      # embedding / attention dim
FFN_DIM    = 32      # feed-forward hidden dim
N_LAYERS   = 2
N_CLASSES  = 4
SEQ_LEN    = 8       # number of timesteps per window


def _transformer_shapes(d: int = D_MODEL, ffn: int = FFN_DIM,
                        inp: int = INPUT_DIM, n_cls: int = N_CLASSES,
                        n_layers: int = N_LAYERS):
    """Return list of (name, shape) for every weight tensor."""
    shapes = []
    for _ in range(n_layers):
        shapes += [
            ("Wq", (inp if _ == 0 else d, d)),   # only first layer projects from inp→d
            ("bq", (d,)),
            ("Wk", (inp if _ == 0 else d, d)),
            ("bk", (d,)),
            ("Wv", (inp if _ == 0 else d, d)),
            ("bv", (d,)),
            ("Wffn1", (d, ffn)),
            ("bffn1", (ffn,)),
            ("Wffn2", (ffn, d)),
            ("bffn2", (d,)),
            ("ln1_g", (d,)),
            ("ln1_b", (d,)),
            ("ln2_g", (d,)),
            ("ln2_b", (d,)),
        ]
    shapes += [
        ("Wcls", (d, n_cls)),
        ("bcls", (n_cls,)),
    ]
    return shapes


# Pre-compute shapes and total weight count once
_SHAPES = _transformer_shapes()
TOTAL_WEIGHTS = sum(int(np.prod(s)) for _, s in _SHAPES)


def init_weights(seed: int = 42) -> np.ndarray:
    """Xavier-uniform init → flat float32 array."""
    rng = np.random.default_rng(seed)
    parts = []
    for name, shape in _SHAPES:
        if len(shape) == 2:
            fan_in, fan_out = shape
            limit = np.sqrt(6.0 / (fan_in + fan_out))
            parts.append(rng.uniform(-limit, limit, shape).astype(np.float32).flatten())
        else:
            if name.startswith("ln") and name.endswith("g"):
                parts.append(np.ones(shape, dtype=np.float32))  # gamma=1
            else:
                parts.append(np.zeros(shape, dtype=np.float32))
    return np.concatenate(parts)


def _unpack(flat: np.ndarray):
    """Flat array → dict of weight tensors."""
    weights, idx = {}, 0
    for i, (name, shape) in enumerate(_SHAPES):
        size = int(np.prod(shape))
        weights[f"{i}_{name}"] = flat[idx:idx + size].reshape(shape)
        idx += size
    return weights


def _layer_norm(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray,
                eps: float = 1e-5) -> np.ndarray:
    mu  = x.mean(axis=-1, keepdims=True)
    std = x.std(axis=-1, keepdims=True) + eps
    return gamma * (x - mu) / std + beta


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / (e.sum(axis=-1, keepdims=True) + 1e-9)


def forward_sequence(X_seq: np.ndarray, flat: np.ndarray) -> np.ndarray:
    """
    X_seq : (seq_len, input_dim)  — one window of sensor readings
    flat  : (TOTAL_WEIGHTS,)

    Returns (N_CLASSES,) softmax probabilities.
    """
    w = _unpack(flat)
    h = X_seq.astype(np.float32)  # (S, input_dim)

    shape_idx = 0
    for layer in range(N_LAYERS):
        base = shape_idx

        Wq = w[f"{base+0}_Wq"];  bq = w[f"{base+1}_bq"]
        Wk = w[f"{base+2}_Wk"];  bk = w[f"{base+3}_bk"]
        Wv = w[f"{base+4}_Wv"];  bv = w[f"{base+5}_bv"]
        Wf1 = w[f"{base+6}_Wffn1"];  bf1 = w[f"{base+7}_bffn1"]
        Wf2 = w[f"{base+8}_Wffn2"];  bf2 = w[f"{base+9}_bffn2"]
        g1  = w[f"{base+10}_ln1_g"]; b1  = w[f"{base+11}_ln1_b"]
        g2  = w[f"{base+12}_ln2_g"]; b2  = w[f"{base+13}_ln2_b"]

        # single-head self-attention
        Q = h @ Wq + bq                         # (S, D)
        K = h @ Wk + bk
        V = h @ Wv + bv
        scale = np.sqrt(D_MODEL).astype(np.float32)
        att   = _softmax(Q @ K.T / scale)        # (S, S)
        attn_out = att @ V                        # (S, D)

        # residual + layernorm 1
        # if first layer, h is (S, input_dim), need to handle dim mismatch
        if h.shape[-1] != attn_out.shape[-1]:
            h = attn_out  # no residual on first layer (projection changes dim)
        else:
            h = _layer_norm(h + attn_out, g1, b1)

        # FFN
        ffn = np.maximum(0.0, h @ Wf1 + bf1) @ Wf2 + bf2  # (S, D)
        h   = _layer_norm(h + ffn, g2, b2)

        shape_idx += 14  # 14 tensors per layer

    # mean pool over sequence → (D,)
    pooled = h.mean(axis=0)

    # classifier
    cls_base = N_LAYERS * 14
    Wcls = w[f"{cls_base}_Wcls"]
    bcls = w[f"{cls_base+1}_bcls"]
    logits = pooled @ Wcls + bcls
    e = np.exp(logits - logits.max())
    return e / e.sum()


def batch_forward(X_windows: np.ndarray, flat: np.ndarray) -> np.ndarray:
    """
    X_windows : (n, seq_len, input_dim)
    Returns   : (n, N_CLASSES) softmax probabilities
    """
    return np.array([forward_sequence(X_windows[i], flat) for i in range(len(X_windows))])


def make_windows(X: np.ndarray, seq_len: int = SEQ_LEN) -> np.ndarray:
    """
    Slide a window over flat sensor samples.
    X : (n, input_dim)  →  returns (n_windows, seq_len, input_dim)
    Pads with zeros if n < seq_len.
    """
    n = len(X)
    if n < seq_len:
        pad = np.zeros((seq_len - n, X.shape[1]), dtype=np.float32)
        X = np.vstack([X, pad])
        n = seq_len
    windows = []
    for i in range(0, n - seq_len + 1, seq_len):
        windows.append(X[i:i + seq_len])
    return np.array(windows, dtype=np.float32)


def window_labels(y: np.ndarray, seq_len: int = SEQ_LEN) -> np.ndarray:
    """Majority-vote label for each non-overlapping window."""
    n = len(y)
    if n < seq_len:
        return np.array([int(np.bincount(y).argmax())], dtype=np.int32)
    labels = []
    for i in range(0, n - seq_len + 1, seq_len):
        chunk = y[i:i + seq_len]
        labels.append(int(np.bincount(chunk).argmax()))
    return np.array(labels, dtype=np.int32)


def cross_entropy(X_windows: np.ndarray, y_win: np.ndarray, flat: np.ndarray) -> float:
    probs = batch_forward(X_windows, flat)
    n = len(y_win)
    return float(-np.sum(np.log(probs[np.arange(n), y_win] + 1e-9)) / n)


def accuracy(X_windows: np.ndarray, y_win: np.ndarray, flat: np.ndarray) -> float:
    probs = batch_forward(X_windows, flat)
    return float(np.mean(np.argmax(probs, axis=1) == y_win))


def grad(X_windows: np.ndarray, y_win: np.ndarray, flat: np.ndarray,
         eps: float = 1e-3) -> np.ndarray:
    """
    Numerical gradient via central differences.
    Slower than backprop but keeps the code self-contained and correct.
    Only used for small batches — the transformer is tiny (< 2k weights).
    """
    g = np.zeros_like(flat)
    loss0 = cross_entropy(X_windows, y_win, flat)
    for i in range(len(flat)):
        flat[i] += eps
        lp = cross_entropy(X_windows, y_win, flat)
        flat[i] -= 2 * eps
        lm = cross_entropy(X_windows, y_win, flat)
        flat[i] += eps
        g[i] = (lp - lm) / (2 * eps)
    return g
