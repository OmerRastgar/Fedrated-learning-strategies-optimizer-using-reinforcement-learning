# RL Environment for Federated Learning Strategy Optimization — Specification v2

---

## 1. Architecture Overview

The environment treats the **entire FL simulation pipeline** (Clients + Aggregator + Data Stream)
as the **External World**. The RL agent acts as a **Meta-Orchestrator**: at the start of each
communication round it selects a configuration; the environment executes that configuration and
returns an observation and scalar reward.

### 1.1 Revised Control Loop

```
       ┌─────────────────────────────────────────────────────────────────┐
       │                         RL Agent (PPO)                          │
       │          Policy π(a | s)  ←  Value Baseline V(s)               │
       └──────────────────────────┬──────────────────────────────────────┘
                                  │  Action a_t ∈ MultiDiscrete
                                  │  [Algo, LR, Epochs, Batch, Quant, K]
                                  ▼
  ┌──────────────────────────────────────────────────────────────────────────┐
  │                    FL Evaluation Environment (Env)                       │
  │                                                                          │
  │  ┌──────────────────────┐            ┌──────────────────────────────┐    │
  │  │   Sensor Profile     │──(Data)───>│  Simulated FL Clients (×N)   │    │
  │  │  (Seeded Generator)  │            │  ├─ Local SGD                │    │
  │  │  · Modality          │            │  ├─ RAM / FLOPs Tracking     │    │
  │  │  · Input Dimension   │            │  └─ Heterogeneity Model      │    │
  │  │  · Class Imbalance   │            └──────────────┬───────────────┘    │
  │  │  · Noise Level       │                           │ Δw_i (compressed) │
  │  └──────────────────────┘                           ▼                   │
  │                                       ┌──────────────────────────────┐  │
  │                                       │    Central Aggregator        │  │
  │                                       │  FedAvg / FedProx /          │  │
  │                                       │  FedNova / SCAFFOLD          │  │
  │                                       └──────────────┬───────────────┘  │
  │                                                      │ Global w_t        │
  └──────────────────────────────────────────────────────┼──────────────────┘
                                                         │
                      ┌──────────────────────────────────┴──────────────────┐
                      │  Observation s_{t+1}:                                │
                      │  [sensor_id, dim, target_acc, global_acc,            │
                      │   delta_loss, norm_bw, norm_ram, round_frac,         │
                      │   client_variance, quant_level]                      │
                      │                                                       │
                      │  Reward r_t = w1·Acc − w2·BW − w3·RAM + w4·Conv     │
                      └─────────────────────────────────────────────────────┘
```

**Key changes from v1:**
- Added `client_variance` and `round_frac` to the observation (the agent needs to know how
  heterogeneous clients are and how far through the budget it is).
- Added a convergence bonus term `w4·Conv` to the reward — the agent should be rewarded for
  *reaching* accuracy quickly, not just for the final value.
- Added `K` (participating client fraction) as a sixth action dimension.
- Replaced `FedMa` with `FedNova` / `SCAFFOLD`, which are the algorithms actually in common use.

---

## 2. Component Specifications

### 2.1 Action Space — `MultiDiscrete`

| Dimension | Choices | Values |
|-----------|---------|--------|
| `algo` | 4 | `[FedAvg, FedProx, FedNova, SCAFFOLD]` |
| `lr` | 4 | `[0.0001, 0.001, 0.01, 0.1]` |
| `local_epochs` | 10 | Mapped → `[1, 2, 3, 5, 8, 10, 12, 15, 18, 20]` via lookup table |
| `batch_size` | 4 | `[16, 32, 64, 128]` |
| `quantization` | 3 | `[None, Float16, Int8]` |
| `client_fraction` | 4 | `[0.25, 0.50, 0.75, 1.00]` of total clients |

> **Why a lookup table for epochs instead of a raw integer range?**
> `MultiDiscrete([20])` encodes epochs as 0–19, then the code uses `+ 1` to get 1–20. This
> is fragile: any off-by-one introduced during logging or replay corrupts the run. A fixed
> lookup table makes the mapping explicit and self-documenting.

```python
EPOCH_TABLE   = [1, 2, 3, 5, 8, 10, 12, 15, 18, 20]
LR_TABLE      = [1e-4, 1e-3, 1e-2, 1e-1]
BATCH_TABLE   = [16, 32, 64, 128]
CLIENT_FRAC   = [0.25, 0.50, 0.75, 1.00]
ALGO_TABLE    = ["fedavg", "fedprox", "fednova", "scaffold"]
QUANT_TABLE   = [None, "float16", "int8"]
```

### 2.2 Observation Space — `Box(10,)`

All components are **independently clipped to [0.0, 1.0]** before they are stacked.
The normalization scheme for each component must be documented so that evaluation scripts
can reproduce it without reading the environment internals.

| Index | Field | Normalization |
|-------|-------|---------------|
| 0 | `sensor_type_id` | `id / (N_SENSOR_TYPES − 1)` |
| 1 | `input_dim` | `log2(dim) / log2(MAX_DIM)` (log scale; avoids domination by large dims) |
| 2 | `target_accuracy` | Raw in [0, 1] |
| 3 | `global_accuracy` | Raw in [0, 1] |
| 4 | `delta_loss` | `clip(delta / MAX_DELTA, 0, 1)` |
| 5 | `norm_bandwidth` | `bytes / MAX_BW_BYTES` |
| 6 | `norm_ram` | `ram_mb / MAX_RAM_MB` |
| 7 | `round_fraction` | `current_round / max_rounds` |
| 8 | `client_variance` | Normalized variance of client loss values in [0, 1] |
| 9 | `quant_level` | `quant_idx / 2.0` (passthrough of last action's quant) |

> **Design note:** `input_dim` uses log₂ scaling because sensor dimensions span multiple
> orders of magnitude (e.g., 4-channel IMU vs 224×224 image). Linear normalization would
> make low-dimensional sensors indistinguishable to the policy.

### 2.3 Reward Function

$$R_t = w_1 \cdot \text{Acc}_t - w_2 \cdot \text{NormBW}_t - w_3 \cdot \text{NormRAM}_t + w_4 \cdot \text{Conv}_t$$

Where:

$$\text{Conv}_t = \max\!\left(0,\; \frac{\text{Acc}_t - \text{Acc}_{t-1}}{\Delta t}\right)$$

- **`Conv_t`** rewards the *rate of improvement* per round, not just the instantaneous
  accuracy. This discourages the agent from stalling on a mediocre plateau.
- **Default weights:** `w1=0.50, w2=0.25, w3=0.15, w4=0.10`
- **Reward is clipped to `[−1.0, 1.0]`** before being returned. SB3's PPO is sensitive
  to reward scale; unnormalized rewards cause erratic value-function estimates.

**Early-termination bonus:** If `global_accuracy ≥ target_accuracy` before `max_rounds`,
a one-time bonus of `+1.0` is added to the terminal reward. This strongly incentivizes
sample efficiency.

---

## 3. SensorProfile Interface

The `SensorProfile` is a dependency injected into the environment at construction time.
Defining an explicit abstract base class enforces the contract and makes it trivial to
swap in real sensor hardware profiles later.

```python
from abc import ABC, abstractmethod
import numpy as np

class SensorProfile(ABC):
    """Abstract contract for all sensor data generators."""

    @property
    @abstractmethod
    def sensor_type_id(self) -> int:
        """Integer ID in [0, N_SENSOR_TYPES − 1]."""

    @property
    @abstractmethod
    def input_dim(self) -> int:
        """Raw feature dimension of one data sample."""

    @property
    @abstractmethod
    def target_accuracy(self) -> float:
        """Minimum acceptable global model accuracy for this sensor."""

    @property
    @abstractmethod
    def n_clients(self) -> int:
        """Total number of simulated FL clients for this profile."""

    @abstractmethod
    def reset_generator(self, seed: int | None = None) -> None:
        """Reset the internal RNG. Must be called in env.reset()."""

    @abstractmethod
    def get_client_data_stats(self) -> dict:
        """
        Return per-client data statistics for heterogeneity modelling.
        Expected keys: {'n_samples': list[int], 'class_dist': list[np.ndarray]}
        """
```

---

## 4. Production-Ready Environment Implementation

```python
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Any

# ── Lookup tables (single source of truth) ───────────────────────────────────
EPOCH_TABLE  = [1, 2, 3, 5, 8, 10, 12, 15, 18, 20]
LR_TABLE     = [1e-4, 1e-3, 1e-2, 1e-1]
BATCH_TABLE  = [16, 32, 64, 128]
CLIENT_FRAC  = [0.25, 0.50, 0.75, 1.00]
ALGO_TABLE   = ["fedavg", "fedprox", "fednova", "scaffold"]
QUANT_TABLE  = [None, "float16", "int8"]

MAX_DIM     = 1024        # cap for log-normalisation
MAX_DELTA   = 2.0         # maximum expected loss delta
MAX_BW_MB   = 500.0       # maximum per-round bandwidth in MB
MAX_RAM_MB  = 4096.0      # maximum per-round RAM in MB
N_SENSOR_TYPES = 8        # total number of distinct sensor modalities


class FederatedLearningEnv(gym.Env):
    """
    RL environment for Federated Learning hyperparameter optimisation.

    Compatible with Farama Gymnasium ≥ 0.29 and Stable-Baselines3 ≥ 2.0.

    Parameters
    ----------
    sensor_profile : SensorProfile
        Dependency-injected data generator. Swap to change the FL scenario.
    max_rounds : int
        Episode length in FL communication rounds.
    reward_weights : tuple[float, float, float, float]
        (w_accuracy, w_bandwidth, w_ram, w_convergence)
    render_mode : str | None
        "human" prints per-step diagnostics; None silences all output.
    """

    metadata = {"render_modes": ["human"]}

    OBS_DIM = 10

    def __init__(
        self,
        sensor_profile,          # SensorProfile
        max_rounds: int = 50,
        reward_weights: tuple = (0.50, 0.25, 0.15, 0.10),
        render_mode: str | None = None,
    ):
        super().__init__()
        assert render_mode is None or render_mode in self.metadata["render_modes"]
        self.render_mode = render_mode
        self.sensor      = sensor_profile
        self.max_rounds  = max_rounds
        self.w           = reward_weights

        # Action space: [algo, lr, epochs, batch, quantization, client_frac]
        self.action_space = spaces.MultiDiscrete(
            [len(ALGO_TABLE), len(LR_TABLE), len(EPOCH_TABLE),
             len(BATCH_TABLE), len(QUANT_TABLE), len(CLIENT_FRAC)]
        )

        # Observation space: 10-dim continuous vector, all in [0, 1]
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(self.OBS_DIM,), dtype=np.float32
        )

        # Episode state — initialised properly in reset()
        self._round        = 0
        self._prev_acc     = 0.0
        self._last_obs     = np.zeros(self.OBS_DIM, dtype=np.float32)

    # ── Gymnasium API ─────────────────────────────────────────────────────────

    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)

        self._round    = 0
        self._prev_acc = 0.0

        # Re-seed the sensor data generator for reproducibility
        self.sensor.reset_generator(seed=seed)

        obs = self._make_observation(
            global_acc=0.0,
            delta_loss=1.0,
            norm_bw=0.0,
            norm_ram=0.0,
            client_variance=0.0,
            quant_idx=0,
        )
        self._last_obs = obs
        return obs, {}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        self._round += 1

        # ── Decode actions via lookup tables ──────────────────────────────
        algo_idx, lr_idx, epoch_idx, batch_idx, quant_idx, frac_idx = action
        config = {
            "algo"    : ALGO_TABLE[algo_idx],
            "lr"      : LR_TABLE[lr_idx],
            "epochs"  : EPOCH_TABLE[epoch_idx],
            "batch"   : BATCH_TABLE[batch_idx],
            "quant"   : QUANT_TABLE[quant_idx],
            "frac"    : CLIENT_FRAC[frac_idx],
        }

        # ── Execute one FL round ──────────────────────────────────────────
        m = self._simulate_fl_round(config)

        # ── Build observation ─────────────────────────────────────────────
        obs = self._make_observation(
            global_acc      = m["accuracy"],
            delta_loss      = m["loss_delta"],
            norm_bw         = m["norm_bw"],
            norm_ram        = m["norm_ram"],
            client_variance = m["client_variance"],
            quant_idx       = quant_idx,
        )
        self._last_obs = obs

        # ── Compute reward ────────────────────────────────────────────────
        w1, w2, w3, w4 = self.w
        convergence_bonus = max(0.0, m["accuracy"] - self._prev_acc)
        reward = (
            w1 * m["accuracy"]
            - w2 * m["norm_bw"]
            - w3 * m["norm_ram"]
            + w4 * convergence_bonus
        )
        reward = float(np.clip(reward, -1.0, 1.0))

        # ── Termination conditions ────────────────────────────────────────
        target_reached = m["accuracy"] >= self.sensor.target_accuracy
        terminated     = bool(target_reached)
        truncated      = bool(self._round >= self.max_rounds)

        if terminated:
            # Early-completion bonus: scales with rounds remaining
            rounds_saved = self.max_rounds - self._round
            reward = float(np.clip(reward + 1.0 + 0.01 * rounds_saved, -1.0, 2.0))

        self._prev_acc = m["accuracy"]

        info = {
            "round"            : self._round,
            "config"           : config,
            "accuracy"         : m["accuracy"],
            "norm_bw"          : m["norm_bw"],
            "norm_ram"         : m["norm_ram"],
            "convergence_bonus": convergence_bonus,
        }

        if self.render_mode == "human":
            self.render()

        return obs, reward, terminated, truncated, info

    def render(self) -> None:
        if self.render_mode != "human":
            return
        m = self._last_obs
        print(
            f"[Round {self._round:03d}] "
            f"acc={m[3]:.3f}  bw={m[5]:.3f}  ram={m[6]:.3f}  "
            f"variance={m[8]:.3f}"
        )

    def close(self) -> None:
        pass  # Release external resources here if the simulator requires it

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _make_observation(
        self,
        global_acc: float,
        delta_loss: float,
        norm_bw: float,
        norm_ram: float,
        client_variance: float,
        quant_idx: int,
    ) -> np.ndarray:
        """Build and bounds-check the 10-dim observation vector."""
        log_max = np.log2(MAX_DIM) if MAX_DIM > 1 else 1.0
        log_dim = np.log2(max(self.sensor.input_dim, 1)) / log_max

        obs = np.array([
            self.sensor.sensor_type_id / max(N_SENSOR_TYPES - 1, 1),  # 0
            np.clip(log_dim, 0.0, 1.0),                                # 1
            float(self.sensor.target_accuracy),                         # 2
            np.clip(global_acc, 0.0, 1.0),                             # 3
            np.clip(delta_loss / MAX_DELTA, 0.0, 1.0),                 # 4
            np.clip(norm_bw, 0.0, 1.0),                                # 5
            np.clip(norm_ram, 0.0, 1.0),                               # 6
            self._round / self.max_rounds,                              # 7
            np.clip(client_variance, 0.0, 1.0),                        # 8
            quant_idx / max(len(QUANT_TABLE) - 1, 1),                  # 9
        ], dtype=np.float32)

        assert self.observation_space.contains(obs), (
            f"Observation out of bounds: {obs}"
        )
        return obs

    def _simulate_fl_round(self, config: dict) -> dict:
        """
        Stub FL simulator. Replace with real client/aggregator calls.

        All returned values must respect the bounds documented in Section 2.2
        so that `_make_observation` does not silently clip valid simulator data.
        """
        t        = self._round
        epochs   = config["epochs"]
        quant    = QUANT_TABLE.index(config["quant"])
        batch    = BATCH_TABLE.index(config["batch"])
        frac     = config["frac"]

        # Accuracy grows with rounds and local epochs; quant adds a small penalty
        quant_penalty = [0.0, 0.005, 0.015][quant]
        acc = min(0.05 + (t * 0.018 * (epochs / 10.0) * frac) - quant_penalty, 0.98)

        # Bandwidth scales with client fraction and quantisation level
        bw_factor       = [1.0, 0.6, 0.35][quant]
        norm_bw         = np.clip(frac * bw_factor, 0.0, 1.0)

        # RAM scales with batch size and epoch count
        norm_ram        = np.clip((batch / 3.0) * 0.4 + (epochs / 20.0) * 0.3, 0.0, 1.0)

        # Synthetic client variance (high early, low late)
        client_variance = np.clip(1.0 - (t / self.max_rounds), 0.0, 1.0)

        # Loss delta decreases as training progresses
        loss_delta      = max(MAX_DELTA * (1.0 - t / self.max_rounds), 0.0)

        return {
            "accuracy"        : float(acc),
            "loss_delta"      : float(loss_delta),
            "norm_bw"         : float(norm_bw),
            "norm_ram"        : float(norm_ram),
            "client_variance" : float(client_variance),
        }
```

---

## 5. Framework Selection Rationale

| Framework | Primary Strength | Limitation for This Use Case | Verdict |
|-----------|-----------------|------------------------------|---------|
| **Farama Gymnasium** | Universal environment API; supported by every major RL library | Provides no algorithms — purely an interface layer | **Required (Environment Layer)** |
| **Stable-Baselines3 (SB3)** | Reliable, well-tested PPO/SAC/DQN implementations; native `MultiDiscrete` support | Single-process only; no distributed rollout collection | **Recommended (Algorithm Layer)** |
| **Ray / RLlib** | Horizontal scalability across hundreds of workers; built-in async rollouts | Substantial configuration overhead; debugging distributed failures is non-trivial | **Appropriate if** running ≥ 500 parallel FL simulations; **overkill** for single-machine research |
| **CleanRL** | Single-file reference implementations; ideal for ablation studies and debugging | No production-ready model saving or hyperparameter search integration | **Useful** for validating that a custom reward function behaves as expected before committing to SB3 |
| **PettingZoo** | Native MARL with explicit per-agent observation/action separation | Treats FL clients as independent agents, which adds unnecessary coordination overhead when only the orchestrator has a learned policy | **Not Recommended** |
| **Optuna (HPO)** | Efficient Bayesian search; trivial to integrate with any Python callable | Not an RL algorithm — cannot exploit temporal structure across rounds | **Alternative baseline** to compare against; useful to confirm RL adds value over random search |

### Recommended Stack

```
Farama Gymnasium  ←  custom environment wrapper (this spec)
        ↓
Stable-Baselines3 PPO  ←  MultiDiscrete-native policy
        ↓
Optuna  ←  outer loop: tune PPO's own hyperparameters (clip_range, n_steps, ent_coef)
```

---

## 6. Key Fixes Applied vs v1

| Issue in v1 | Fix in v2 |
|-------------|-----------|
| `epochs + 1` off-by-one hack | Explicit `EPOCH_TABLE` lookup; index 0 → 1 epoch |
| `dimension / 10.0` can exceed 1.0 | Log₂ normalisation with hard clip |
| Hardcoded `0.90` target accuracy in observation | Sourced from `sensor.target_accuracy` |
| Missing `render()` and `close()` | Both implemented; Gymnasium compliance enforced |
| `render_mode` not accepted in `__init__` | Accepted, validated, stored |
| Reward unbounded — destabilises PPO value function | Clipped to `[−1.0, 1.0]` |
| `normalized_ram` can silently exceed 1.0 | `np.clip` applied; assertion confirms bounds |
| No convergence incentive — agent can plateau | `w4 · Conv_t` term added to reward |
| `FedMa` not a standard algorithm name | Replaced with `FedNova` and `SCAFFOLD` |
| No abstract interface for `SensorProfile` | `SensorProfile` ABC defined in Section 3 |
| `client_variance` absent from obs | Added as index 8; enables better heterogeneity response |
| No partial client participation | `client_fraction` added as sixth action dimension |

---

## 7. MuJoCo Sensor Simulator (v2.1 Update)

### 7.1 Overview

The sensor simulator was upgraded from a synthetic signal generator to a **MuJoCo physics-based simulator** to provide realistic sensor data where strategy choice actually matters.

**Problem with v2.0:**
- Synthetic data had 40x variance gap between classes
- Every strategy achieved 100% accuracy
- RL environment could not differentiate between strategies
- No realistic sensor artifacts

**Solution in v2.1:**
- MuJoCo rigid body physics simulation
- Window-statistics feature extraction (100 timesteps → 9 features)
- Configurable per-client noise model
- Realistic class overlap where strategy differentiation is possible

### 7.2 Architecture

```
MuJoCo XML Model (imu_sensor.xml)
    ↓
Rigid Body Physics (100 Hz simulation)
    ↓
Accelerometer + Quaternion Sensors
    ↓
Window-Statistics Feature Extraction
    ↓
Per-Client Noise Model
    ↓
9-Dimensional Feature Vector
```

### 7.3 Files

| File | Description |
|------|-------------|
| `rl_environment/mujoco_models/imu_sensor.xml` | MuJoCo physics model |
| `rl_environment/mujoco_sensor.py` | MuJoCo sensor simulator |
| `rl_environment/sensor_mujoco_wrapper.py` | Backward-compatible wrapper |
| `MUJOCO_SENSOR_FINDINGS.md` | Detailed test results and findings |

### 7.4 Activity Simulation

| Class | Activity | Simulation Method |
|-------|----------|-------------------|
| 0 | STILL | No actuation, gravity only |
| 1 | WALKING | Sinusoidal arm swing (2 Hz) + vertical bounce |
| 2 | SHAKING | Random perturbations (8 Hz) + forces |
| 3 | TAPPING | Sharp impulses at specific times |

### 7.5 Feature Vector

| Index | Feature | Calculation | Physical Meaning |
|-------|---------|-------------|------------------|
| 0 | accel_x | mean(accel[:,0]) | Device orientation |
| 1 | accel_y | mean(accel[:,1]) | Device orientation |
| 2 | accel_z | mean(accel[:,2]) | Gravity direction |
| 3 | gyro_x | std(gyro[:,0]) | Motion intensity |
| 4 | gyro_y | std(gyro[:,1]) | Motion intensity |
| 5 | gyro_z | std(gyro[:,2]) | Motion intensity |
| 6 | accel_mag | RMS(accel) | Overall energy |
| 7 | jerk_mag | P95(‖Δaccel‖) | Spike detection |
| 8 | zcr | mean(sign changes) | Periodicity |

### 7.6 Noise Model

Each client gets unique noise parameters:

```python
{
    "accel_bias": N(0, 0.08),           # ±0.08g
    "gyro_bias": N(0, 0.03),            # ±0.03 rad/s
    "accel_scale": 1.0 + N(0, 0.05),    # ±5%
    "gyro_scale": 1.0 + N(0, 0.08),     # ±8%
    "cross_coupling": U(0.02, 0.10),    # 2-10%
    "noise_std": U(0.01, 0.05),         # 0.01-0.05g
    "drift_amplitude": U(0, 0.03),      # 0-0.03g
}
```

### 7.7 Test Results Summary

**Strategy Differentiation Achieved:**
- Single-sample accuracy: 12.5% to 100% (depending on strategy)
- Best: SGD + FedAvg, lr=0.01, 10 epochs → 100% single accuracy
- Worst: Momentum + centered_clipping → 12.5% accuracy

**Inference Method Impact:**
- confidence_0.5: 100% accuracy (21% coverage)
- single: 62.5% accuracy (100% coverage)
- ema_0.9: 29.2% accuracy (100% coverage)

**Key Finding:** The MuJoCo sensor produces data where **strategy choice actually matters**, enabling meaningful RL optimization.

### 7.8 Usage

```python
# Generate MuJoCo sensor data
from rl_environment.sensor_mujoco_wrapper import make_dataset, make_client_datasets

X_train, y_train, X_test, y_test = make_dataset(samples_per_class=40, seed=42)

# Per-client data with unique noise
client_data = make_client_datasets(n_clients=4, samples_per_class=40, seed=42)

# Run strategy comparison
# python -m rl_environment.compare_strategies --rounds 10 --clients 4 --samples 20
```

### 7.9 Recommendations

**For RL Training:**
- Target accuracy: 0.85 (allows more exploration)
- Max rounds: 20-30
- Reward weights: w1=0.50, w2=0.25, w3=0.15, w4=0.10

**Baseline Strategy:**
- Training: SGD, lr=0.01, 10 epochs, batch=32
- Aggregation: FedAvg
- Inference: confidence_0.5 or single-sample

**Robust Deployment:**
- Training: Adam, lr=0.001, 15 epochs
- Aggregation: FedProx (handles non-IID)
- Inference: EMA α=0.8

### 7.10 Why SGD Appears to Beat Adam

**Short Answer:** The synthetic sensor data is too clean — Adam's advantages (adaptive LR, momentum) don't help with trivially separable data.

**Detailed Analysis:**

| Factor | Impact |
|--------|--------|
| Dataset size | 40 samples/class → high variance, seed-dependent results |
| Data cleanliness | Classes linearly separable → SGD's high LR converges fast |
| Learning rate | Adam lr=0.001 vs SGD lr=0.01 → SGD takes larger steps |
| Per-round regeneration | New data each round → SGD's fast convergence compounds |
| Noise absence | No gradient noise → Adam's adaptive LR unnecessary |

**Test Results (seed-dependent):**

| Seed | SGD (lr=0.01, 10ep) | Adam (lr=0.001, 10ep) | Winner |
|------|---------------------|----------------------|--------|
| 0 | 43.8% | 37.5% | SGD |
| 42 | 31.3% | 53.1% | Adam |

**When Adam Should Win:**
- MuJoCo sensor with realistic noise
- Non-IID data distribution
- Larger datasets (100+ samples/class)
- Label noise (5% flipped labels)
- Longer training (20+ epochs)

**Recommendation:** Use MuJoCo sensor for fair optimizer comparison. Adam's adaptive learning rates should provide better convergence on realistic, noisy sensor data.