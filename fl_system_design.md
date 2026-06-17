# Sensor-Agnostic FL Strategy Evaluation System

A summary of the system design discussed for evaluating federated learning
strategies across different sensors, training approaches, inference methods,
and aggregation algorithms — with the goal of running hundreds of experiments
to find the best combination for any given sensor and deployment scenario.

---

## 1. The Problem This Solves

The current ESP32 FL setup (main.cpp) uses one fixed combination of choices:
- Vanilla SGD training
- Single-sample inference
- FedAvg weighted aggregation

There is no principled way to know if this is the best combination, or how
much better an alternative would perform. Testing every combination manually
on real hardware is impractical — each run requires reflashing, physically
performing activities, and reading serial output.

The system described here replaces that manual process with an automated,
repeatable, sensor-agnostic evaluation framework.

---

## 2. Core Design Insight

The FL system and the sensor are independent concerns. The sensor determines
what values go into the input vector. The FL system determines how those
values are learned, classified, and aggregated. If you separate these cleanly,
you can swap the sensor without touching the FL pipeline, and you can test
every FL strategy combination without touching the sensor simulation.

```
┌─────────────────────┐        ┌──────────────────────────────────┐
│   Sensor Simulator  │──────▶│        FL Evaluation Pipeline     │
│  (fixed, seeded,    │ data   │  training strategy               │
│   deterministic)    │        │  inference strategy              │
└─────────────────────┘        │  aggregation strategy            │
                                │  hyperparameters                 │
                                └──────────────────────────────────┘
                                              │
                                              ▼
                                      reward / metrics
                                  (accuracy, convergence,
                                   stability, cost)
```

Same simulator output every run → any difference in results is purely
due to strategy choice, not data variance. This is a controlled experiment.

---

## 3. The Sensor Simulator

### What it is not
A physics engine. You do not need PyBullet, Gazebo, or any rigid body
simulation for this. Physics engines are needed when you want to simulate
*how a body moves*. Here you only need to simulate *what a sensor reads*
given a known activity or condition.

### What it is
A seeded, parameterised signal generator. Each sensor profile defines the
statistical and temporal characteristics of its output per class. The RNG
is seeded so the output is identical across every run.

### Signal characteristics per sensor type

**MPU6050 — activity classification**
```
STILL    → accel near (0, 0, 1g), near-zero gyro, small Gaussian noise
WALKING  → periodic accel ~2Hz with step impulses, moderate gyro
SHAKING  → high amplitude broadband accel, high gyro, irregular
TAPPING  → short accel impulse spikes, near-zero between taps
```

**Gas sensor (MQ-series / BME680) — leak detection**
```
NORMAL   → stable low ppm, slow ambient drift
CO_LEAK  → exponential rise in CO ppm, temp increase
GAS_LEAK → rapid CH4/propane rise, high rate of change
SMOKE    → broadband VOC + CO spike, humidity change
```

**ECG / health sensor — anomaly detection**
```
NORMAL       → regular periodic signal, consistent RR interval
ARRHYTHMIA   → irregular RR intervals, variable amplitude
TACHYCARDIA  → high frequency, compressed RR intervals
BRADYCARDIA  → low frequency, extended RR intervals
```

**Vibration / industrial — fault detection**
```
NORMAL         → low broadband noise floor
BEARING_FAULT  → harmonic spikes at fault frequencies
IMBALANCE      → dominant fundamental frequency component
LOOSENESS      → sub-harmonic and broadband energy increase
```

### Sensor profile interface

Each sensor is defined by a profile with these fields:

```python
SensorProfile(
    name        = "MPU6050",
    input_dim   = 9,
    classes     = ["STILL", "WALKING", "SHAKING", "TAPPING"],
    generator   = mpu6050_signal_fn,   # function(class_idx, n_samples, seed) -> array
    noise_model = gaussian_noise_fn,   # function(samples) -> samples + noise
    sample_rate = 5,                   # Hz
    value_range = (-4.0, 4.0),         # for normalisation reference
)
```

Swapping from MPU6050 to gas sensor means passing a different profile.
The rest of the pipeline is unchanged.

---

## 4. The FL Evaluation Pipeline

This is the system being evaluated, not changed. It mirrors what runs on the
real ESP32 / server setup but runs entirely in Python for speed.

### Components

**Client (simulates ESP32)**
- Receives global model weights from server
- Pulls N samples from the simulator for the current round
- Runs local training using the assigned training strategy
- Sends updated weights + n_samples back to server

**Server (simulates FL_Server.py)**
- Holds global model weights
- Waits for M client updates per round
- Aggregates using the assigned aggregation strategy
- Broadcasts new global weights

**Evaluator**
- After each round, runs inference on a held-out test set
- Records accuracy, loss, convergence epoch, inference stability score
- Computes reward signal for the RL agent

### Strategy dimensions being searched

| Dimension | Options |
|---|---|
| Training optimizer | SGD, Momentum SGD, Adam, k-NN |
| Local epochs | 5, 10, 15, 20, 30 |
| Samples per class | 20, 40, 60 |
| Learning rate | 0.1, 0.01, 0.001, 0.0001 |
| Inference method | Single-sample, majority vote (N=3,5,7), EMA (α=0.7,0.9), confidence threshold |
| Aggregation | FedAvg weighted, FedAvg equal, FedMedian, FedProx |
| Clients per round | 1, 2, 3, 5 |
| FL rounds | 5, 10, 20 |

Full grid search across all of these is combinatorially large (~50,000+
combinations). This is where RL replaces grid search.

---

## 5. Where RL Fits

### The agent
The RL agent is a strategy selector. At the start of each experiment it
chooses a combination of values from the strategy dimensions above.

### The environment
One complete FL run (N rounds, M clients, fixed simulator data) using the
chosen strategy combination. The environment is stationary and deterministic
given the same seed.

### The reward function
Composite reward balancing multiple objectives:

```
R = w1 * final_accuracy
  - w2 * epochs_to_converge      (fewer = better)
  - w3 * total_bytes_uploaded    (communication cost)
  + w4 * inference_stability     (1 - flicker_rate)
  - w5 * memory_overhead         (Adam > SGD > k-NN)
```

Weights w1-w5 are tunable per deployment scenario:
- Battery-constrained IoT device → high w3, high w5
- Safety-critical sensor → high w1, high w4
- Research benchmark → high w1 only

### Why RL over grid search
Grid search treats each strategy dimension independently. RL discovers
interactions — e.g. Adam + high epochs + EMA inference may interact
differently than SGD + low epochs + majority vote. RL finds these
non-obvious combinations that grid search would only reach by exhaustion.

### Existing work to build on
- **Flower (flwr)** — FL simulation framework, Python, well maintained.
  Handles client/server communication boilerplate. Good base to wrap in RL loop.
- **FedML** — research FL framework with built-in simulation environment.
- RL for FL client selection — adjacent work on GitHub, search
  "federated learning RL client selection" and "AutoFL".
- The specific angle of using RL to search training + inference + aggregation
  strategy simultaneously is less explored — this is where the work is novel.

---

## 6. Running Hundreds of Experiments

Because the simulator is deterministic and the pipeline runs in Python:

- One full FL run (10 rounds, 2 clients, 40 samples/class) takes seconds
- 1000 strategy combinations can be evaluated in minutes on a laptop
- Results are fully reproducible — same seed = same data = same result
- No hardware required until validation of the winning strategy

### Experiment output per run
```
{
  "sensor": "MPU6050",
  "strategy": {
    "optimizer": "adam",
    "epochs": 25,
    "inference": "ema_0.9",
    "aggregation": "fedavg_weighted",
    "clients": 2
  },
  "results": {
    "final_accuracy": 0.94,
    "convergence_round": 4,
    "bytes_uploaded": 12480,
    "inference_stability": 0.91,
    "reward": 0.87
  }
}
```

All runs logged to a database or CSV. Best strategies surface automatically
by sorting on reward.

---

## 7. Sensor Swap Workflow

Once the framework is built, adding a new sensor is:

1. Define a new SensorProfile with its signal generator and noise model
2. Define class names and input dimension
3. Run the same RL strategy search against the new profile
4. Compare: do the best strategies transfer across sensors, or is the
   optimal combination sensor-specific?

That cross-sensor comparison — whether FL strategy optima are universal or
sensor-dependent — is itself a research finding.

---

## 8. Validation on Real Hardware

Simulation finds the best strategy combination. Real hardware validates it.

```
Simulation → best strategy found → flash to ESP32 with that strategy
           → collect real sensor data → compare accuracy vs simulation
           → measure sim-to-real gap
```

The sim-to-real gap will be smaller for IMU (physics is clean) and larger
for gas sensors (cross-sensitivity, drift, non-linearity). Quantifying that
gap per sensor type is another result.

---

## 9. Build Order

1. Sensor simulator with SensorProfile interface (MPU6050 first)
2. Python FL pipeline (client + server + evaluator) using Flower or custom
3. Single strategy run working end-to-end with logged results
4. Grid search over small strategy subset to validate the pipeline
5. RL agent wrapping the FL environment
6. Full strategy search for MPU6050
7. Gas sensor profile + repeat search
8. Cross-sensor strategy comparison
9. Real hardware validation of top-N strategies per sensor

---

## 10. Summary

| Component | What it is | Why it matters |
|---|---|---|
| Sensor simulator | Seeded signal generator per sensor profile | Deterministic data = fair comparison |
| Sensor profile | Plugin interface defining signal + noise per sensor | Swap sensor without changing FL code |
| FL pipeline | Python simulation of client/server training | Runs in seconds vs minutes on hardware |
| Strategy space | All combinations of optimizer, inference, aggregation | Exhaustive search across every option |
| RL agent | Strategy selector optimising reward | Finds non-obvious strategy interactions |
| Reward function | Weighted accuracy + efficiency metrics | Tunable per deployment scenario |
| Real hardware | Validation only | Confirms simulation findings hold in practice |
