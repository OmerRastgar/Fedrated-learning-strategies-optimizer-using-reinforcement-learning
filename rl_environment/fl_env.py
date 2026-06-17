"""
FederatedLearningEnv — Gymnasium environment for RL-based FL strategy optimisation.

Action space  : MultiDiscrete([11, 4, 10, 4, 3, 4, 8])
  [algo, lr, epochs, batch_size, quantization, client_fraction, train_strategy]

Observation   : Box(10,) — all components clipped to [0, 1]

Reward        : w1*acc - w2*bw - w3*ram + w4*conv  clipped to [-1, 1]
                +1.0 early-termination bonus when target accuracy is reached

Adding a new strategy to any dimension:
  1. Add the function to training.py / aggregation.py / inference.py registry
  2. Add its key to the corresponding TABLE below — the action space resizes automatically
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from rl_environment.sensor_profiles import SensorProfile

# ── Action lookup tables — add entries here to expand the search space ────────

# Aggregation algorithms (passed to fl_runner as config["algo"])
ALGO_TABLE = [
    "fedavg",
    "simple_avg",
    "fedprox",
    "fednova",
    "scaffold",
    "median",
    "trimmed_mean",
    "fedavg_momentum",
    "krum",
    "bulyan",
    "centered_clipping",
]

# Local learning rates
LR_TABLE = [1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2, 1e-1, 2e-1]

# Local epochs per round (lookup table avoids off-by-one bugs)
EPOCH_TABLE = [1, 2, 3, 5, 8, 10, 12, 15, 18, 20]

# Mini-batch sizes
BATCH_TABLE = [8, 16, 32, 64, 128, 256]

# Weight quantisation before upload
QUANT_TABLE = [None, "float16", "int8"]

# Fraction of total clients participating each round
CLIENT_FRAC = [0.25, 0.50, 0.75, 1.00]

# Local training optimiser (passed to fl_runner as config["train_strategy"])
TRAIN_TABLE = [
    "sgd",
    "momentum",
    "nesterov",
    "rmsprop",
    "adagrad",
    "adam",
    "adamw",
    "knn",
]

MAX_DIM        = 1024
MAX_DELTA      = 2.0
N_SENSOR_TYPES = 8


class FederatedLearningEnv(gym.Env):
    """
    RL environment wrapping a real FL pipeline.

    The agent controls 7 dimensions per round:
      0  aggregation algorithm
      1  local learning rate
      2  local epochs
      3  mini-batch size
      4  weight quantisation
      5  client participation fraction
      6  local training optimiser

    Parameters
    ----------
    sensor_profile : SensorProfile
    fl_runner      : callable | None
        Called as fl_runner(config) -> metrics dict each step.
        Falls back to built-in stub when None.
    max_rounds     : int
    reward_weights : (w_acc, w_bw, w_ram, w_conv)
    render_mode    : "human" | None
    """

    metadata = {"render_modes": ["human"]}
    OBS_DIM  = 10

    def __init__(
        self,
        sensor_profile: SensorProfile,
        fl_runner=None,
        max_rounds: int = 50,
        reward_weights: tuple = (0.50, 0.25, 0.15, 0.10),
        render_mode: str | None = None,
    ):
        super().__init__()
        assert render_mode is None or render_mode in self.metadata["render_modes"]

        self.render_mode = render_mode
        self.sensor      = sensor_profile
        self.fl_runner   = fl_runner
        self.max_rounds  = max_rounds
        self.w           = reward_weights

        # action space auto-sizes from the tables above
        self.action_space = spaces.MultiDiscrete([
            len(ALGO_TABLE),    # aggregation
            len(LR_TABLE),      # learning rate
            len(EPOCH_TABLE),   # epochs
            len(BATCH_TABLE),   # batch size
            len(QUANT_TABLE),   # quantisation
            len(CLIENT_FRAC),   # client fraction
            len(TRAIN_TABLE),   # training optimiser  ← new dimension
        ])

        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(self.OBS_DIM,), dtype=np.float32
        )

        self._round    = 0
        self._prev_acc = 0.0
        self._last_obs = np.zeros(self.OBS_DIM, dtype=np.float32)

    # ── Gymnasium API ─────────────────────────────────────────────────────────

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._round    = 0
        self._prev_acc = 0.0
        self.sensor.reset_generator(seed=seed)
        obs = self._make_obs(0.0, 1.0, 0.0, 0.0, 0.0, 0)
        self._last_obs = obs
        return obs, {}

    def step(self, action):
        self._round += 1
        algo_idx, lr_idx, epoch_idx, batch_idx, quant_idx, frac_idx, train_idx = action

        config = {
            "algo"           : ALGO_TABLE[algo_idx],
            "lr"             : LR_TABLE[lr_idx],
            "epochs"         : EPOCH_TABLE[epoch_idx],
            "batch"          : BATCH_TABLE[batch_idx],
            "quant"          : QUANT_TABLE[quant_idx],
            "frac"           : CLIENT_FRAC[frac_idx],
            "train_strategy" : TRAIN_TABLE[train_idx],
        }

        m = self.fl_runner(config) if self.fl_runner else self._stub(config)

        obs = self._make_obs(
            m["accuracy"], m["loss_delta"],
            m["norm_bw"], m["norm_ram"],
            m["client_variance"], quant_idx,
        )
        self._last_obs = obs

        w1, w2, w3, w4 = self.w
        conv   = max(0.0, m["accuracy"] - self._prev_acc)
        reward = float(np.clip(
            w1 * m["accuracy"] - w2 * m["norm_bw"] - w3 * m["norm_ram"] + w4 * conv,
            -1.0, 1.0
        ))

        terminated = bool(m["accuracy"] >= self.sensor.target_accuracy)
        truncated  = bool(self._round >= self.max_rounds)

        if terminated:
            rounds_saved = self.max_rounds - self._round
            reward = float(np.clip(reward + 1.0 + 0.01 * rounds_saved, -1.0, 2.0))

        self._prev_acc = m["accuracy"]

        info = {"round": self._round, "config": config, **m, "convergence_bonus": conv}
        if self.render_mode == "human":
            self.render()
        return obs, reward, terminated, truncated, info

    def render(self):
        o = self._last_obs
        cfg = getattr(self, "_last_config", {})
        print(
            f"[Round {self._round:03d}] "
            f"acc={o[3]:.3f}  bw={o[5]:.3f}  ram={o[6]:.3f}  var={o[8]:.3f}  "
            f"algo={cfg.get('algo','')}  train={cfg.get('train_strategy','')}"
        )

    def close(self):
        pass

    # ── helpers ───────────────────────────────────────────────────────────────

    def _make_obs(self, acc, delta_loss, norm_bw, norm_ram, variance, quant_idx):
        log_max = np.log2(MAX_DIM)
        log_dim = np.log2(max(self.sensor.input_dim, 1)) / log_max
        obs = np.array([
            self.sensor.sensor_type_id / max(N_SENSOR_TYPES - 1, 1),
            np.clip(log_dim, 0.0, 1.0),
            float(self.sensor.target_accuracy),
            np.clip(acc, 0.0, 1.0),
            np.clip(delta_loss / MAX_DELTA, 0.0, 1.0),
            np.clip(norm_bw, 0.0, 1.0),
            np.clip(norm_ram, 0.0, 1.0),
            self._round / self.max_rounds,
            np.clip(variance, 0.0, 1.0),
            quant_idx / max(len(QUANT_TABLE) - 1, 1),
        ], dtype=np.float32)
        assert self.observation_space.contains(obs), f"Obs out of bounds: {obs}"
        return obs

    def _stub(self, config: dict) -> dict:
        """Fallback stub — used when no fl_runner is provided."""
        t      = self._round
        epochs = config["epochs"]
        quant  = QUANT_TABLE.index(config["quant"])
        batch  = BATCH_TABLE.index(config["batch"])
        frac   = config["frac"]

        # training strategy affects convergence speed in the stub
        train_boost = {
            "sgd": 0.8, "momentum": 1.0, "nesterov": 1.05,
            "rmsprop": 1.0, "adagrad": 0.9, "adam": 1.1,
            "adamw": 1.1, "knn": 0.7,
        }.get(config.get("train_strategy", "adam"), 1.0)

        quant_penalty = [0.0, 0.005, 0.015][quant]
        acc      = min(0.05 + t * 0.018 * (epochs / 10.0) * frac * train_boost - quant_penalty, 0.98)
        norm_bw  = float(np.clip(frac * [1.0, 0.6, 0.35][quant], 0.0, 1.0))
        norm_ram = float(np.clip((batch / 5.0) * 0.4 + (epochs / 20.0) * 0.3, 0.0, 1.0))
        return {
            "accuracy"        : float(acc),
            "loss_delta"      : float(max(MAX_DELTA * (1.0 - t / self.max_rounds), 0.0)),
            "norm_bw"         : norm_bw,
            "norm_ram"        : norm_ram,
            "client_variance" : float(np.clip(1.0 - t / self.max_rounds, 0.0, 1.0)),
        }
