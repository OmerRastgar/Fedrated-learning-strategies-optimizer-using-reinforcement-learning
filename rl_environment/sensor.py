"""
Seeded, deterministic sensor data generator for the MPU6050 IMU.

Classes: STILL=0, WALKING=1, SHAKING=2, TAPPING=3
Features (9): accel_x, accel_y, accel_z, gyro_x, gyro_y, gyro_z,
              accel_magnitude, jerk_magnitude, zero_crossing_rate
"""

import numpy as np

CLASS_NAMES = ["STILL", "WALKING", "SHAKING", "TAPPING"]
N_CLASSES   = len(CLASS_NAMES)
INPUT_DIM   = 9


def generate_samples(class_idx: int, n_samples: int, rng: np.random.Generator) -> np.ndarray:
    """
    Returns (n_samples, INPUT_DIM) float32 array for a given class.
    rng must be seeded externally so callers control reproducibility.
    """
    if class_idx == 0:       # STILL — near-zero motion, gravity on z
        accel = rng.normal([0.0, 0.0, 1.0], [0.02, 0.02, 0.02], (n_samples, 3))
        gyro  = rng.normal([0.0, 0.0, 0.0], [0.01, 0.01, 0.01], (n_samples, 3))

    elif class_idx == 1:     # WALKING — periodic 2 Hz step pattern
        t     = np.linspace(0, 2 * np.pi * n_samples / 5, n_samples)
        accel = rng.normal(0, 0.10, (n_samples, 3))
        accel[:, 2] += 1.0 + 0.3 * np.sin(t * 2.0)
        gyro  = rng.normal(0, 0.05, (n_samples, 3))
        gyro[:, 0]  += 0.15 * np.sin(t)

    elif class_idx == 2:     # SHAKING — high amplitude broadband
        accel = rng.normal(0, 0.8, (n_samples, 3))
        gyro  = rng.normal(0, 0.5, (n_samples, 3))

    else:                    # TAPPING — quiet background, sharp impulse spikes
        accel = rng.normal(0, 0.05, (n_samples, 3))
        gyro  = rng.normal(0, 0.02, (n_samples, 3))
        n_taps = max(1, n_samples // 8)
        tap_idx = rng.choice(n_samples, size=n_taps, replace=False)
        accel[tap_idx] += rng.normal(0, 1.5, (n_taps, 3))

    # derived features
    magnitude = np.linalg.norm(accel, axis=1, keepdims=True)
    jerk      = np.vstack([np.zeros((1, 3)), np.diff(accel, axis=0)])
    jerk_mag  = np.linalg.norm(jerk, axis=1, keepdims=True)
    zcr       = (np.diff(np.sign(accel[:, 0])) != 0).astype(np.float32)
    zcr       = np.append(zcr, 0.0).reshape(-1, 1)

    return np.hstack([accel, gyro, magnitude, jerk_mag, zcr]).astype(np.float32)


def make_dataset(
    samples_per_class: int = 40,
    seed: int = 0,
    test_ratio: float = 0.2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build a fixed train/test split. Same seed → identical data every run.

    Returns: X_train, y_train, X_test, y_test
    """
    rng = np.random.default_rng(seed)
    X, y = [], []
    for cls in range(N_CLASSES):
        samples = generate_samples(cls, samples_per_class, rng)
        X.append(samples)
        y.extend([cls] * samples_per_class)

    X = np.vstack(X).astype(np.float32)
    y = np.array(y, dtype=np.int32)

    # shuffle
    idx = rng.permutation(len(y))
    X, y = X[idx], y[idx]

    split = int(len(y) * (1 - test_ratio))
    return X[:split], y[:split], X[split:], y[split:]


def make_client_datasets(
    n_clients: int = 4,
    samples_per_class: int = 40,
    seed: int = 0,
    iid: bool = True,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Returns a list of (X, y) per client.

    iid=True  → each client gets a uniform random sample of the global dataset.
    iid=False → Dirichlet split, each client skews toward different classes.
    """
    rng   = np.random.default_rng(seed)
    X_all, y_all = [], []
    for cls in range(N_CLASSES):
        samples = generate_samples(cls, samples_per_class * n_clients, rng)
        X_all.append(samples)
        y_all.extend([cls] * (samples_per_class * n_clients))

    X_all = np.vstack(X_all).astype(np.float32)
    y_all = np.array(y_all, dtype=np.int32)

    if iid:
        idx = rng.permutation(len(y_all))
        X_all, y_all = X_all[idx], y_all[idx]
        chunks = np.array_split(np.arange(len(y_all)), n_clients)
        return [(X_all[c], y_all[c]) for c in chunks]

    # non-IID: Dirichlet partition
    alpha     = 0.5
    client_data: list[list] = [[] for _ in range(n_clients)]
    for cls in range(N_CLASSES):
        cls_idx = np.where(y_all == cls)[0]
        rng.shuffle(cls_idx)
        proportions = rng.dirichlet(np.ones(n_clients) * alpha)
        proportions = (proportions * len(cls_idx)).astype(int)
        proportions[-1] = len(cls_idx) - proportions[:-1].sum()  # fix rounding
        start = 0
        for c, count in enumerate(proportions):
            client_data[c].extend(cls_idx[start:start + count].tolist())
            start += count

    result = []
    for indices in client_data:
        if not indices:
            result.append((np.zeros((0, INPUT_DIM), np.float32), np.zeros(0, np.int32)))
        else:
            result.append((X_all[indices], y_all[indices]))
    return result
