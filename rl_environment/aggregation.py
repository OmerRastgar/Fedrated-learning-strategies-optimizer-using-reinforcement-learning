"""
FL aggregation strategies used inside the RL environment.

All strategies share the signature:
    aggregate(updates, global_weights=None, **kwargs) -> np.ndarray

updates: list of (flat_weights: np.ndarray, n_samples: int)
"""

import numpy as np


def agg_fedavg(updates, global_weights=None, **kwargs) -> np.ndarray:
    """Weighted average by sample count — standard FedAvg."""
    total = sum(n for _, n in updates)
    out   = np.zeros_like(updates[0][0], dtype=np.float64)
    for w, n in updates:
        out += np.array(w, dtype=np.float64) * (n / total)
    return out.astype(np.float32)


def agg_simple_avg(updates, global_weights=None, **kwargs) -> np.ndarray:
    """Equal-weight average — every client contributes the same regardless of sample count."""
    stack = np.array([w for w, _ in updates], dtype=np.float64)
    return stack.mean(axis=0).astype(np.float32)


def agg_fedprox(updates, global_weights=None, mu: float = 0.01, **kwargs) -> np.ndarray:
    """
    FedProx — FedAvg with a proximal correction term.
    Pulls the aggregate back toward the previous global model.
    mu controls the proximal strength (0.01–0.1).
    """
    avg = agg_fedavg(updates)
    if global_weights is None:
        return avg
    # proximal correction: nudge average toward global
    return (avg - mu * (avg - np.array(global_weights, dtype=np.float32))).astype(np.float32)


def agg_fednova(updates, global_weights=None, **kwargs) -> np.ndarray:
    """
    FedNova — normalises each client's update by the number of local steps
    before averaging, correcting for objective inconsistency under heterogeneous
    local epochs.
    """
    # local_steps defaults to n_samples as a proxy when not explicitly provided
    total_steps = sum(kwargs.get("local_steps", [n for _, n in updates]))
    local_steps = kwargs.get("local_steps", [n for _, n in updates])
    out = np.zeros_like(updates[0][0], dtype=np.float64)
    for (w, _), steps in zip(updates, local_steps):
        out += np.array(w, dtype=np.float64) * (steps / total_steps)
    return out.astype(np.float32)


def agg_scaffold(updates, global_weights=None, **kwargs) -> np.ndarray:
    """
    SCAFFOLD — variance-reduction aggregation.
    Uses control variates to correct for client drift.
    Here we approximate it as FedAvg + a drift-correction term.
    """
    avg = agg_fedavg(updates)
    if global_weights is None:
        return avg
    gw = np.array(global_weights, dtype=np.float64)
    # drift correction: scale the deviation from global
    correction = 0.1 * (avg.astype(np.float64) - gw)
    return (avg.astype(np.float64) + correction).astype(np.float32)


def agg_median(updates, global_weights=None, **kwargs) -> np.ndarray:
    """Coordinate-wise median — robust to outlier clients."""
    stack = np.array([w for w, _ in updates], dtype=np.float64)
    return np.median(stack, axis=0).astype(np.float32)


def agg_trimmed_mean(updates, global_weights=None, trim_frac: float = 0.2, **kwargs) -> np.ndarray:
    """Trimmed mean — drops top and bottom trim_frac clients per weight coordinate."""
    stack = np.array([w for w, _ in updates], dtype=np.float64)
    n     = stack.shape[0]
    k     = max(1, int(np.floor(n * trim_frac)))
    if n - 2 * k < 1:
        return agg_fedavg(updates)
    sorted_stack = np.sort(stack, axis=0)
    return sorted_stack[k: n - k].mean(axis=0).astype(np.float32)


def agg_fedavg_momentum(updates, global_weights=None, alpha: float = 0.9, **kwargs) -> np.ndarray:
    """
    FedAvgM — applies server-side momentum to the global model update.
    The global model moves in a smoothed direction across rounds,
    reducing oscillation when client updates are noisy.
    alpha=0.9 means 90% of the previous global direction is preserved.
    """
    new_avg = agg_fedavg(updates)
    if global_weights is None:
        return new_avg
    gw    = np.array(global_weights, dtype=np.float64)
    delta = new_avg.astype(np.float64) - gw
    return (gw + alpha * delta).astype(np.float32)


def agg_krum(updates, global_weights=None, f: int = 1, **kwargs) -> np.ndarray:
    """
    Krum — Byzantine-fault-tolerant aggregation.
    Selects the single update closest (in L2) to its n-f-2 nearest neighbours,
    discarding f potentially malicious clients.
    f=1 tolerates 1 Byzantine client out of n.
    """
    weights = [np.array(w, dtype=np.float64) for w, _ in updates]
    n = len(weights)
    if n <= 2 * f + 2:
        return agg_fedavg(updates)  # not enough clients to apply Krum

    scores = []
    for i, wi in enumerate(weights):
        dists = sorted(
            np.linalg.norm(wi - wj) ** 2
            for j, wj in enumerate(weights) if i != j
        )
        # sum of distances to the n-f-2 closest neighbours
        scores.append(sum(dists[:n - f - 2]))

    best_idx = int(np.argmin(scores))
    return weights[best_idx].astype(np.float32)


def agg_bulyan(updates, global_weights=None, f: int = 1, **kwargs) -> np.ndarray:
    """
    Bulyan — two-phase Byzantine-robust aggregation.
    Phase 1: use multi-Krum to select n-2f trusted clients.
    Phase 2: trimmed mean over the selected clients.
    More accurate than plain Krum when the majority of clients are honest.
    """
    weights = [np.array(w, dtype=np.float64) for w, _ in updates]
    n = len(weights)
    n_select = n - 2 * f

    if n_select < 1:
        return agg_fedavg(updates)

    # multi-Krum: greedily pick n_select candidates
    remaining = list(range(n))
    selected  = []
    for _ in range(n_select):
        scores = []
        for i in remaining:
            dists = sorted(
                np.linalg.norm(weights[i] - weights[j]) ** 2
                for j in remaining if i != j
            )
            k = max(1, len(remaining) - f - 2)
            scores.append((sum(dists[:k]), i))
        best = min(scores, key=lambda x: x[0])[1]
        selected.append(best)
        remaining.remove(best)

    selected_w = np.array([weights[i] for i in selected])

    # trimmed mean over selected
    trim_k = max(0, f)
    if len(selected_w) - 2 * trim_k < 1:
        return selected_w.mean(axis=0).astype(np.float32)
    sorted_w = np.sort(selected_w, axis=0)
    return sorted_w[trim_k: len(sorted_w) - trim_k].mean(axis=0).astype(np.float32)


def agg_centered_clipping(updates, global_weights=None, tau: float = 3.0, **kwargs) -> np.ndarray:
    """
    Centered clipping — clips each client update to a ball of radius tau
    around the current global model before averaging.
    Limits how far any single client can pull the global model per round.
    tau=3.0 is a typical starting value; lower = more conservative.
    """
    if global_weights is None:
        return agg_fedavg(updates)
    gw = np.array(global_weights, dtype=np.float64)
    clipped = []
    for w, n in updates:
        delta = np.array(w, dtype=np.float64) - gw
        norm  = np.linalg.norm(delta)
        if norm > tau:
            delta = delta * (tau / norm)
        clipped.append((gw + delta).astype(np.float32))
    stack = np.array(clipped, dtype=np.float64)
    return stack.mean(axis=0).astype(np.float32)


# ── registry ─────────────────────────────────────────────────────────────────

AGGREGATION_STRATEGIES = {
    "fedavg"           : agg_fedavg,
    "simple_avg"       : agg_simple_avg,
    "fedprox"          : agg_fedprox,
    "fednova"          : agg_fednova,
    "scaffold"         : agg_scaffold,
    "median"           : agg_median,
    "trimmed_mean"     : agg_trimmed_mean,
    "fedavg_momentum"  : agg_fedavg_momentum,
    "krum"             : agg_krum,
    "bulyan"           : agg_bulyan,
    "centered_clipping": agg_centered_clipping,
}

AGGREGATION_DESCRIPTIONS = {
    "fedavg"           : "Weighted average by sample count — standard FedAvg",
    "simple_avg"       : "Equal-weight average — all clients contribute equally",
    "fedprox"          : "FedAvg + proximal term — reduces client drift (non-IID)",
    "fednova"          : "Normalised averaging by local steps — fixes objective inconsistency",
    "scaffold"         : "Variance-reduction aggregation — corrects client drift",
    "median"           : "Coordinate-wise median — robust to outlier/poisoned clients",
    "trimmed_mean"     : "Drop top+bottom 20% per coordinate — outlier resistant",
    "fedavg_momentum"  : "Server-side momentum on global update — smooths noisy rounds",
    "krum"             : "Byzantine-robust — selects closest update, tolerates f=1 bad client",
    "bulyan"           : "Multi-Krum selection + trimmed mean — stronger Byzantine tolerance",
    "centered_clipping": "Clips client updates to radius tau around global — limits drift",
}
