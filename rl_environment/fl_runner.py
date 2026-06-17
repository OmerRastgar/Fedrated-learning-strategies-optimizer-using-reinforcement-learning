"""
Real FL pipeline runner — replaces the stub in fl_env.py.

FLRunner.run(config) executes one full FL round:
  1. Each selected client trains locally on sensor data
  2. Updates are aggregated with the chosen strategy
  3. Global model is evaluated on the held-out test set
  4. Returns metrics dict consumed by FederatedLearningEnv.step()
"""

import numpy as np
from rl_environment.model import (
    init_weights, forward, accuracy, cross_entropy_loss, TOTAL_WEIGHTS
)
from rl_environment.sensor import make_dataset, make_client_datasets, N_CLASSES
from rl_environment.training import TRAINING_STRATEGIES
from rl_environment.aggregation import AGGREGATION_STRATEGIES
from rl_environment.inference import evaluate_all_inference

# map spec algo names → aggregation keys
_ALGO_TO_AGG = {
    "fedavg" : "fedavg",
    "fedprox": "fedprox",
    "fednova": "fednova",
    "scaffold": "scaffold",
}

# map spec algo names → training strategy
# (all neural-net algos use adam as local optimiser by default;
#  the RL agent controls the aggregation algorithm separately)
_DEFAULT_TRAIN = "adam"

MAX_BW_BYTES = 500.0 * 1024 * 1024   # 500 MB normalisation cap
MAX_RAM_MB   = 4096.0


class FLRunner:
    """
    Stateful FL pipeline that FederatedLearningEnv calls each step.

    All randomness is keyed off (base_seed + round_number) so:
      - Data varies round-to-round (simulates real streaming sensor data)
      - Two FLRunner instances with the same seed see identical data
        → fair comparison between strategies

    Heterogeneous mode
    ------------------
    Pass train_strategy as a list to assign different optimisers per client:
        FLRunner(train_strategy=["adam", "sgd", "momentum", "nesterov"])
    Client i uses strategy i % len(train_strategy).
    This tests whether aggregating diverse optimiser updates is better than
    all clients using the same optimiser.

    The RL agent can also override per-round via config["train_strategy"],
    which applies the same strategy to all clients that round.
    """

    def __init__(
        self,
        n_clients: int              = 4,
        samples_per_class: int      = 40,
        seed: int                   = 0,
        iid: bool                   = True,
        train_strategy: str | list  = "adam",
    ):
        self.n_clients         = n_clients
        self.samples_per_class = samples_per_class
        self.base_seed         = seed
        self.iid               = iid
        self._round            = 0

        # normalise to list — one entry per client (cycled if shorter than n_clients)
        if isinstance(train_strategy, str):
            self._client_strategies = [train_strategy] * n_clients
        else:
            self._client_strategies = [
                train_strategy[i % len(train_strategy)] for i in range(n_clients)
            ]

        # held-out test set — fixed forever
        _, _, self.X_test, self.y_test = make_dataset(
            samples_per_class=samples_per_class * 2,
            seed=seed + 9999,
        )

        self.global_weights = init_weights(seed=seed)
        self._prev_loss     = float("inf")

    @property
    def strategy_label(self) -> str:
        """Human-readable label for the current client strategy assignment."""
        unique = list(dict.fromkeys(self._client_strategies))  # preserves order, deduped
        if len(unique) == 1:
            return unique[0]
        return "+".join(unique)

    def reset(self, seed: int | None = None):
        s = seed if seed is not None else self.base_seed
        self.global_weights = init_weights(seed=s)
        self._prev_loss     = float("inf")
        self._round         = 0

    def run(self, config: dict) -> dict:
        """
        Execute one FL round.

        If config["train_strategy"] is set (RL agent override), all clients
        use that strategy this round. Otherwise each client uses its assigned
        strategy from self._client_strategies.
        """
        self._round += 1
        round_seed   = self.base_seed + self._round

        frac      = config["frac"]
        agg_key   = config["algo"] if config["algo"] in AGGREGATION_STRATEGIES \
                    else _ALGO_TO_AGG.get(config["algo"], "fedavg")
        lr        = config["lr"]
        epochs    = config["epochs"]
        batch     = config["batch"]
        quant     = config["quant"]

        # RL agent override: same strategy for all clients this round
        round_override = config.get("train_strategy", None)

        n_active = max(1, int(np.ceil(self.n_clients * frac)))
        rng      = np.random.default_rng(round_seed)
        chosen   = rng.choice(self.n_clients, size=n_active, replace=False)

        client_data = make_client_datasets(
            n_clients         = self.n_clients,
            samples_per_class = self.samples_per_class,
            seed              = round_seed,
            iid               = self.iid,
        )

        updates   = []
        bw_bytes  = 0.0
        ram_total = 0.0

        for c_idx in chosen:
            X_c, y_c = client_data[c_idx]
            if len(X_c) == 0:
                continue

            # per-client strategy: RL override takes priority, else client's own
            train_key = round_override if round_override else self._client_strategies[c_idx]
            train_fn  = TRAINING_STRATEGIES[train_key]

            train_cfg = {
                "lr"    : lr,
                "epochs": epochs,
                "batch" : batch,
                "seed"  : round_seed + c_idx,  # different shuffle per client
            }

            new_w, _ = train_fn(X_c, y_c, self.global_weights.copy(), train_cfg)
            new_w     = _quantise(new_w, quant)
            updates.append((new_w, len(X_c)))
            bw_bytes  += _weight_bytes(new_w, quant)
            ram_total += (batch * 9 * 4 * epochs) / (1024 * 1024)

        if not updates:
            acc  = accuracy(self.X_test, self.y_test, self.global_weights)
            loss = cross_entropy_loss(self.X_test, self.y_test, self.global_weights)
            return _build_metrics(acc, loss, self._prev_loss, 0.0, 0.0, n_active, self.n_clients)

        agg_fn              = AGGREGATION_STRATEGIES[agg_key]
        self.global_weights = agg_fn(updates, global_weights=self.global_weights)

        acc  = accuracy(self.X_test, self.y_test, self.global_weights)
        loss = cross_entropy_loss(self.X_test, self.y_test, self.global_weights)

        norm_bw  = min(bw_bytes / MAX_BW_BYTES, 1.0)
        norm_ram = min(ram_total / MAX_RAM_MB, 1.0)

        client_accs = []
        for c_idx in chosen:
            X_c, y_c = client_data[c_idx]
            if len(X_c) > 0:
                client_accs.append(accuracy(X_c, y_c, self.global_weights))
        variance = float(np.std(client_accs)) if len(client_accs) > 1 else 0.0

        m = _build_metrics(acc, loss, self._prev_loss, norm_bw, norm_ram, n_active, self.n_clients)
        m["client_variance"] = float(np.clip(variance, 0.0, 1.0))
        self._prev_loss      = loss
        return m


# ── helpers ───────────────────────────────────────────────────────────────────

def _quantise(weights: np.ndarray, quant: str | None) -> np.ndarray:
    if quant == "float16":
        return weights.astype(np.float16).astype(np.float32)
    if quant == "int8":
        scale = np.abs(weights).max() / 127.0 + 1e-9
        return (weights / scale).astype(np.int8).astype(np.float32) * scale
    return weights


def _weight_bytes(weights: np.ndarray, quant: str | None) -> float:
    if quant == "float16":
        return weights.size * 2.0
    if quant == "int8":
        return weights.size * 1.0
    return weights.size * 4.0


def _build_metrics(
    acc, loss, prev_loss, norm_bw, norm_ram, n_active, n_total
) -> dict:
    loss_delta = max(0.0, prev_loss - loss) if prev_loss != float("inf") else 2.0
    variance   = float(np.clip(1.0 - acc, 0.0, 1.0))   # fallback if not set above
    return {
        "accuracy"        : float(np.clip(acc, 0.0, 1.0)),
        "loss_delta"      : float(loss_delta),
        "norm_bw"         : float(norm_bw),
        "norm_ram"        : float(norm_ram),
        "client_variance" : variance,
        "loss"            : float(loss),
        "n_active_clients": n_active,
        "n_total_clients" : n_total,
    }
