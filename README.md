# Federated Learning Strategy Optimizer using Reinforcement Learning

An RL-based, **sensor-agnostic** framework that automatically discovers the best combination of training strategy, aggregation algorithm, and inference method for Federated Learning on IoT sensor devices.

Plug in any sensor — MPU6050 IMU, gas sensor, ECG, vibration, or your own custom profile — and the system finds the FL strategy combination that works best for that sensor's specific data characteristics. No manual tuning required.

---

## What This Does

Running FL on embedded devices involves dozens of interdependent choices: which local optimizer to use, how to aggregate updates from multiple devices, how to post-process predictions, and what hyperparameters to set. Testing these manually is impractical.

This system:
1. **Simulates** the full FL pipeline (clients → training → aggregation → evaluation) in Python
2. **Grid-searches** every combination exhaustively via `compare_strategies.py`
3. **Trains a PPO agent** that learns to adapt strategy per-round based on observed metrics
4. **Matches the Arduino code** — every strategy has a direct equivalent in `arduino_code/`

---

## Project Structure

```
.
├── arduino_code/               ESP32 implementations (SGD, Adam, Momentum, k-NN)
│   ├── main_sgd.cpp
│   ├── main_adam.cpp
│   ├── main_tinyml.cpp         Momentum SGD + LR decay
│   └── main_knn.cpp
│
├── server.py                   FL aggregation server (Flask)
├── dashboard.py                Streamlit visualisation dashboard
├── aggregation.py              Server-side aggregation strategies
├── database.py                 SQLite history store
├── config.py                   Shared model architecture (9→16→8→4, 332 weights)
│
└── rl_environment/             RL optimisation framework
    ├── sensor.py               Seeded MPU6050 signal generator (STILL/WALKING/SHAKING/TAPPING)
    ├── mujoco_sensor.py        Physics-based sensor simulation via MuJoCo
    ├── sensor_profiles.py      SensorProfile ABC + MPU6050 / Gas profiles
    ├── model.py                332-weight neural net in pure NumPy
    ├── transformer_model.py    Tiny encoder-only Transformer (NumPy)
    ├── training.py             8 local training strategies
    ├── aggregation.py          11 aggregation strategies
    ├── inference.py            17 inference strategies
    ├── fl_runner.py            Stateful FL pipeline (heterogeneous client support)
    ├── fl_env.py               Gymnasium environment (7-dimensional action space)
    ├── train_rl.py             PPO training script with entropy decay + parallel envs
    └── compare_strategies.py   Exhaustive grid search (grid / mixed / single-agg modes)
```

---

## Strategies Covered

### Training (8)
| Key | Description |
|---|---|
| `sgd` | Vanilla SGD — fixed LR, mini-batch |
| `momentum` | Momentum SGD + LR decay every 10 epochs |
| `nesterov` | Nesterov Accelerated Gradient — lookahead gradient |
| `rmsprop` | RMSProp — running squared-gradient normalisation |
| `adagrad` | Adagrad — accumulated squared gradients, sparse-friendly |
| `adam` | Adam with bias correction |
| `adamw` | AdamW — Adam + decoupled weight decay |
| `knn` | k-NN — no backprop, stores samples, uploads centroids |

### Aggregation (11)
| Key | Description |
|---|---|
| `fedavg` | Weighted average by sample count |
| `simple_avg` | Equal-weight average |
| `fedprox` | FedAvg + proximal term (μ=0.01) |
| `fednova` | Normalised by local steps |
| `scaffold` | Variance-reduction with drift correction |
| `median` | Coordinate-wise median |
| `trimmed_mean` | Drop top+bottom 20% per coordinate |
| `fedavg_momentum` | Server-side momentum on global update |
| `krum` | Byzantine-robust — nearest-neighbour selection |
| `bulyan` | Multi-Krum + trimmed mean |
| `centered_clipping` | Clips client updates to radius τ around global |

### Inference (17)
| Key | Description |
|---|---|
| `single` | Raw argmax |
| `majority_vote_w3/5/7` | Sliding window majority vote |
| `confidence_0.5/0.7/0.9` | Reject below confidence threshold |
| `ema_0.7/0.8/0.9` | Exponential moving average over probabilities |
| `adaptive_ema` | Confidence-gated EMA (alpha scales with certainty) |
| `margin_0.1/0.2/0.3` | Top-2 probability gap threshold |
| `dist_knn_k3/5/7` | Distance-weighted k-NN votes |

---

## Sensor-Agnostic Design

The sensor and the FL pipeline are completely decoupled. The `SensorProfile` interface is the only contract between them — swap it to change the entire data source without touching a single line of the FL or RL code.

```
┌─────────────────────┐        ┌──────────────────────────────────┐
│   Any Sensor        │──────▶│    FL Evaluation Pipeline         │
│   (plug in yours)   │ data   │  training strategy               │
│                     │        │  inference strategy              │
└─────────────────────┘        │  aggregation strategy            │
                                └──────────────────────────────────┘
                                              │
                                              ▼
                                    ranked strategy results
                                 (accuracy, convergence, cost)
```

### Built-in sensor profiles

| Profile | Classes | Input dim | Target acc | Use case |
|---|---|---|---|---|
| `MPU6050Profile` | STILL, WALKING, SHAKING, TAPPING | 9 | 90% | Activity recognition |
| `GasSensorProfile` | NORMAL, CO_LEAK, GAS_LEAK, SMOKE | 6 | 92% | Safety-critical leak detection |

### Adding your own sensor — 3 steps

```python
# rl_environment/sensor_profiles.py

class MyCustomSensorProfile(SensorProfile):

    @property
    def sensor_type_id(self) -> int:
        return 2               # unique integer ID

    @property
    def input_dim(self) -> int:
        return 12              # your feature vector size

    @property
    def target_accuracy(self) -> float:
        return 0.88            # acceptable accuracy for this application

    @property
    def n_clients(self) -> int:
        return 4

    def reset_generator(self, seed=None):
        self._rng = np.random.default_rng(seed)

    def get_client_data_stats(self) -> dict:
        # return {'n_samples': [...], 'class_dist': [...]}
        ...
```

Then run the full strategy search against your sensor:

```bash
# compare_strategies.py picks up the profile automatically
# just pass it to FLRunner or FederatedLearningEnv

runner = FLRunner(sensor_profile=MyCustomSensorProfile(), ...)
```

The framework will tell you which training + aggregation + inference combination works best **specifically for your sensor's data distribution** — something that may be completely different from what works for another sensor. Cross-sensor comparison is built in: run the same search against multiple profiles and compare the ranked results to see whether FL strategy optima transfer across sensor types or are sensor-specific.

---

## Installation

```bash
pip install gymnasium stable-baselines3 flask streamlit plotly pandas numpy mujoco
```

---

## Quick Start

### 1. Exhaustive grid search (no RL needed)

```bash
# Full grid: all training × aggregation × hyperparams
python -m rl_environment.compare_strategies

# Fix one aggregator, rank all training strategies
python -m rl_environment.compare_strategies --mode single-agg --agg fedavg

# Heterogeneous clients — each client uses a different training strategy
python -m rl_environment.compare_strategies --mode mixed --rounds 20

# Non-IID data split
python -m rl_environment.compare_strategies --iid false
```

### 2. Train the RL agent

```bash
# Default: adam training, IID data, 4 parallel workers
python -m rl_environment.train_rl

# Nesterov, non-IID, 8 parallel workers, 200k steps
python -m rl_environment.train_rl --train-strategy nesterov --iid false --n-envs 8 --timesteps 200000

# See all options
python -m rl_environment.train_rl --help
```

Available `--train-strategy` values: `sgd`, `momentum`, `nesterov`, `rmsprop`, `adagrad`, `adam`, `adamw`, `knn`

### 3. Run the FL server + dashboard

```bash
# Start server (aggregates updates from real ESP32 devices)
python server.py --clients 2 --strategy fedavg

# Launch dashboard
streamlit run dashboard.py
```

---

## RL Environment Details

**Action space** — `MultiDiscrete([11, 8, 10, 6, 3, 4, 8])` — 506,880 possible combinations per round:

| Dimension | Choices | Controls |
|---|---|---|
| 0 | 11 | Aggregation algorithm |
| 1 | 8 | Local learning rate |
| 2 | 10 | Local epochs |
| 3 | 6 | Mini-batch size |
| 4 | 3 | Weight quantisation (None / float16 / int8) |
| 5 | 4 | Client participation fraction (25–100%) |
| 6 | 8 | Local training optimiser |

**Observation** — `Box(10,)` all normalised to [0, 1]:
sensor type, log input dim, target accuracy, current accuracy, loss delta, bandwidth, RAM, round fraction, client variance, quantisation level

**Reward** — `w1·acc − w2·bw − w3·ram + w4·convergence_rate`, clipped to [−1, 1], with +1.0 early-termination bonus

**Exploration** — entropy coefficient decays from 0.05 → 0.002 over the first 40% of training to force broad exploration before exploitation

---

## Simulation → Real Hardware Pipeline

The workflow moves in three stages: simulate, optimise, validate.

```
Stage 1 — Physics simulation (MuJoCo)
  ↓  find best FL strategy combination
Stage 2 — Strategy optimisation (RL / grid search)
  ↓  flash winning strategy to ESP32
Stage 3 — Real hardware validation (FL server + dashboard)
```

### Stage 1 — MuJoCo physics engine

`rl_environment/mujoco_sensor.py` drives a rigid-body simulation of a device attached to a limb. Real physics produces the accelerometer and gyroscope readings instead of hand-crafted signal equations — the sensor output emerges from the simulation naturally.

Each client gets a **unique noise profile** that models real-world sensor variation:

| Noise source | Range | What it simulates |
|---|---|---|
| Accelerometer bias | ±0.08g | Manufacturing offset |
| Gyroscope bias | ±0.03 rad/s | Temperature drift |
| Scale error | ±5–8% | Gain variation between units |
| Cross-axis coupling | 2–10% | Axis misalignment |
| White noise | 0.01–0.05g | Electrical noise floor |
| Slow drift | 0–0.03g | Thermal drift over time |
| Label noise | 5% | Annotation errors in real data |

The statistical signal generator in `sensor.py` is also available as a faster fallback when MuJoCo is not installed.

**Controlled experiment guarantee:** all data is pre-generated from a fixed seed before the strategy comparison loop. Every strategy sees exactly the same sensor readings — any difference in results is purely due to strategy choice, not data variance.

### Stage 2 — Strategy optimisation

Run the grid search or RL agent against the simulated data to find the best combination:

```bash
# Grid search — exhaustive, no training required
python -m rl_environment.compare_strategies --mode grid

# RL agent — learns to adapt strategy per-round
python -m rl_environment.train_rl --timesteps 200000 --n-envs 4
```

The output ranks every training × aggregation × inference combination by accuracy, bandwidth cost, and RAM usage. The top-N strategies are the candidates to flash to real hardware.

### Stage 3 — Real hardware validation

Flash the winning strategy to the ESP32 (`arduino_code/`), start the FL server, and monitor live training rounds in the dashboard:

```bash
# Start the FL aggregation server
python server.py --clients 2 --strategy fedavg

# Launch the monitoring dashboard
streamlit run dashboard.py
```

The dashboard shows:
- Per-round global model accuracy and weight evolution
- Per-device contribution breakdown and L2 distance from global
- Live event timeline (model pulls, weight uploads, aggregation rounds)
- Side-by-side comparison of all 5 aggregation strategies on the same round's data
- PCA and cosine similarity between client weight vectors

The sim-to-real gap — how much accuracy drops going from simulation to the physical device — is itself a measurable result. It will be smaller for IMU data (clean physics) and larger for gas sensors (cross-sensitivity, non-linearity).

---

## Heterogeneous Client Mode

Test whether mixing multiple training strategies across clients improves aggregation:

```bash
python -m rl_environment.compare_strategies --mode mixed
```

Output includes a direct verdict:
```
Heterogeneous vs Homogeneous:
  Best mixed  : 0.8821  (adam+nesterov+momentum + scaffold)
  Best single : 0.8654  (adam + scaffold)
  Δ = +0.0167  →  MIXED WINS — diverse optimisers help aggregation
```

The `FLRunner` also accepts a list for `train_strategy`:
```python
runner = FLRunner(train_strategy=["adam", "nesterov", "sgd", "momentum"])
# Client i uses strategy i % len(list)
```

---

## Hardware

No GPU required. The FL model has 332 weights — GPU overhead for a matrix this small is slower than CPU. A 4-core laptop runs 100k timesteps in ~10–30 minutes depending on training strategy complexity.

---

## Adding New Strategies

Everything is registry-based. To add a new training strategy:

1. Add a function to `rl_environment/training.py`:
```python
def train_mymethod(X, y, flat, config):
    ...
    return new_weights, {"final_loss": ..., "final_acc": ..., "losses": [...]}
```

2. Register it:
```python
TRAINING_STRATEGIES["mymethod"] = train_mymethod
```

The action space in `fl_env.py`, the CLI choices in `train_rl.py`, and the grid search in `compare_strategies.py` all update automatically.

Same pattern applies for aggregation (`aggregation.py`) and inference (`inference.py`).
