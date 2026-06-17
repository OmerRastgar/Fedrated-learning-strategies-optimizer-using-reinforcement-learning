"""
Aggregation strategies for Federated Learning.

All strategies share the same signature:
    aggregate(updates, current_global=None, **kwargs) -> (avg_weights, contributions)

updates:
    list of (client_id: str, flat_weights: np.ndarray, n_samples: int)

current_global:
    the current global model flat weights (np.ndarray) — needed by some strategies

contributions (returned):
    list of dicts — per-node breakdown for the dashboard:
    [{"client_id", "n_samples", "weight_fraction", "l2_norm", "contribution_norm"}, ...]

Available strategies (pass name string to get_strategy()):
    "fedavg"        — weighted average by sample count  (standard FL)
    "simple_avg"    — plain unweighted mean              (rolling average, all nodes equal)
    "median"        — coordinate-wise median             (robust to outliers/bad nodes)
    "trimmed_mean"  — drop top & bottom k% before averaging (outlier resistant)
    "momentum"      — exponential moving average toward new aggregate (smooth convergence)
"""

import numpy as np

# ── shared contribution builder ───────────────────────────────────────────────

def _build_contributions(updates: list, fractions: list) -> list:
    return [
        {
            "client_id":         cid,
            "n_samples":         int(n),
            "weight_fraction":   float(frac),
            "l2_norm":           float(np.linalg.norm(w)),
            "contribution_norm": float(np.linalg.norm(np.array(w) * frac)),
        }
        for (cid, w, n), frac in zip(updates, fractions)
    ]


# ── Strategy 1: FedAvg (weighted by sample count) ────────────────────────────

def fedavg(updates: list, current_global=None, **kwargs) -> tuple:
    """
    Standard FedAvg — each node's weight scales with how many samples it trained on.
    A node with 100 samples contributes twice as much as one with 50.
    Best when nodes have unequal dataset sizes and you trust all of them.
    """
    total = sum(n for _, _, n in updates)
    fracs = [n / total for _, _, n in updates]
    avg   = np.zeros_like(updates[0][1], dtype=float)
    for (_, w, _), frac in zip(updates, fracs):
        avg += np.array(w, dtype=float) * frac
    return avg, _build_contributions(updates, fracs)


# ── Strategy 2: Simple Average (equal weight / rolling average) ───────────────

def simple_avg(updates: list, current_global=None, **kwargs) -> tuple:
    """
    Unweighted mean — every node contributes equally regardless of sample count.
    Equivalent to a rolling average across nodes.
    Good when you don't trust sample counts, or all nodes are roughly balanced.
    """
    n_nodes = len(updates)
    frac    = 1.0 / n_nodes
    fracs   = [frac] * n_nodes
    avg     = np.mean([np.array(w, dtype=float) for _, w, _ in updates], axis=0)
    return avg, _build_contributions(updates, fracs)


# ── Strategy 3: Coordinate-wise Median ───────────────────────────────────────

def median(updates: list, current_global=None, **kwargs) -> tuple:
    """
    Takes the median value at each weight position across all nodes.
    Highly robust — a single compromised or drifted node cannot pull the global
    model far from the majority. Good for detecting outlier nodes.
    Each node gets equal fraction (median ignores sample count).
    """
    stack = np.array([np.array(w, dtype=float) for _, w, _ in updates])
    avg   = np.median(stack, axis=0)
    n     = len(updates)
    fracs = [1.0 / n] * n
    return avg, _build_contributions(updates, fracs)


# ── Strategy 4: Trimmed Mean ──────────────────────────────────────────────────

def trimmed_mean(updates: list, current_global=None, trim_frac: float = 0.2, **kwargs) -> tuple:
    """
    At each weight position, sort values across nodes, drop the top and bottom
    trim_frac fraction, then average the rest.
    trim_frac=0.2 → drops the highest 20% and lowest 20% of nodes per weight.
    Requires at least 3 nodes to be useful. Falls back to fedavg if too few nodes.
    Good for mixed-quality networks where some sensors may be noisy or miscalibrated.
    """
    stack = np.array([np.array(w, dtype=float) for _, w, _ in updates])
    n     = stack.shape[0]
    k     = max(1, int(np.floor(n * trim_frac)))

    if n - 2 * k < 1:
        # not enough nodes to trim — fall back to fedavg
        return fedavg(updates, current_global)

    sorted_stack = np.sort(stack, axis=0)
    trimmed      = sorted_stack[k: n - k, :]
    avg          = trimmed.mean(axis=0)

    # contributions: nodes that survived trimming most contribute equally
    kept_frac = 1.0 / (n - 2 * k)
    fracs     = [kept_frac] * n   # approximate — trimming is per-weight not per-node
    return avg, _build_contributions(updates, fracs)


# ── Strategy 5: Momentum (exponential moving average) ────────────────────────

def momentum(updates: list, current_global: np.ndarray = None,
             alpha: float = 0.7, **kwargs) -> tuple:
    """
    New global = alpha * fedavg(new_updates) + (1 - alpha) * current_global

    alpha=0.7 → 70% new information, 30% memory of previous global.
    Lower alpha = more inertia, smoother but slower to adapt.
    Useful when nodes send noisy updates — smooths out round-to-round jitter.
    Requires current_global; falls back to fedavg if not provided.
    """
    new_avg, contributions = fedavg(updates, current_global)

    if current_global is None:
        return new_avg, contributions

    blended = alpha * new_avg + (1.0 - alpha) * np.array(current_global, dtype=float)

    # adjust contribution fractions to reflect the blend
    for c in contributions:
        c["weight_fraction"]   *= alpha
        c["contribution_norm"] *= alpha

    return blended, contributions


# ── registry ──────────────────────────────────────────────────────────────────

STRATEGIES = {
    "fedavg":       fedavg,
    "simple_avg":   simple_avg,
    "median":       median,
    "trimmed_mean": trimmed_mean,
    "momentum":     momentum,
}

STRATEGY_DESCRIPTIONS = {
    "fedavg":       "Weighted by sample count — standard FedAvg",
    "simple_avg":   "Equal weight per node — rolling average",
    "median":       "Coordinate-wise median — robust to outliers",
    "trimmed_mean": "Drop top+bottom 20% per weight — outlier resistant",
    "momentum":     "Exponential moving average (α=0.7) — smooth convergence",
}


def get_strategy(name: str):
    """Return the aggregation function for the given strategy name."""
    if name not in STRATEGIES:
        raise ValueError(f"Unknown strategy '{name}'. Choose from: {list(STRATEGIES.keys())}")
    return STRATEGIES[name]


def compare_all(updates: list, current_global: np.ndarray = None) -> dict:
    """
    Run every strategy on the same set of updates.
    Returns {strategy_name: (avg_weights, contributions)}.
    Useful for the dashboard comparison page.
    """
    results = {}
    for name, fn in STRATEGIES.items():
        results[name] = fn(updates, current_global=current_global)
    return results


def l2_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Euclidean distance between two flat weight vectors."""
    return float(np.linalg.norm(np.array(a) - np.array(b)))
