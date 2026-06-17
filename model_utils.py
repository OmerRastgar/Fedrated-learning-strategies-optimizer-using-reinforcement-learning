import numpy as np
from config import LAYER_SHAPES, INPUT_DIM, HIDDEN1, HIDDEN2, OUTPUT_DIM, TOTAL_WEIGHTS

LAYER_NAMES = ["W1", "b1", "W2", "b2", "W3", "b3"]


def flatten_weights(nested: list) -> np.ndarray:
    """Nested layer list → 1-D numpy array of length TOTAL_WEIGHTS."""
    flat = []
    for layer in nested:
        arr = np.array(layer, dtype=float)
        flat.extend(arr.flatten().tolist())
    return np.array(flat, dtype=float)


def split_layers(flat: np.ndarray) -> list:
    """1-D array → nested list matching LAYER_SHAPES."""
    layers = []
    idx = 0
    for shape in LAYER_SHAPES:
        size = int(np.prod(shape))
        layers.append(np.array(flat[idx:idx + size]).reshape(shape).tolist())
        idx += size
    return layers


def layer_names() -> list:
    return LAYER_NAMES


def weight_index_to_name(flat_idx: int) -> str:
    """
    Map a flat weight index to a human-readable name.
    E.g. index 5 → 'W1[0][5]', bias index → 'b1[3]'
    """
    idx = 0
    for name, shape in zip(LAYER_NAMES, LAYER_SHAPES):
        size = int(np.prod(shape))
        if flat_idx < idx + size:
            local = flat_idx - idx
            if len(shape) == 2:
                r, c = divmod(local, shape[1])
                return f"{name}[{r}][{c}]"
            else:
                return f"{name}[{local}]"
        idx += size
    return f"weight_{flat_idx}"


def layer_flat_ranges() -> dict:
    """Return {layer_name: (start, end)} index ranges in the flat vector."""
    ranges = {}
    idx = 0
    for name, shape in zip(LAYER_NAMES, LAYER_SHAPES):
        size = int(np.prod(shape))
        ranges[name] = (idx, idx + size)
        idx += size
    return ranges
