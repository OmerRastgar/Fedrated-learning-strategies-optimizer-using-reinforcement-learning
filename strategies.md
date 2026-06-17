# FL Strategy Reference

Covers every strategy currently implemented or planned across three areas:
training (on-device), inference (on-device), and FL aggregation (server).
Use this as the experiment planning reference before writing more code.

---

## 1. Training Strategies

These control how the ESP32 learns from collected sensor data each round.
All strategies collect the same 4-class IMU data (STILL / WALKING / SHAKING / TAPPING)
before running the training step.

---

### 1.1 Vanilla SGD — `main_sgd.cpp`

**How it works**
For each sample, compute the forward pass, get the cross-entropy + softmax gradient,
and immediately update weights using a fixed learning rate. Samples are visited in
round-robin class order (all STILL, then WALKING, etc.) every epoch.

**Parameters**
- Samples per class: 40
- Epochs: 15
- Learning rate: 0.01 (fixed)
- Optimizer: SGD, no momentum

**Pros**
- Simplest possible — easy to reason about
- Low memory (no extra buffers)
- Good baseline to beat

**Cons**
- Fixed LR means it can overshoot early or stall late
- Round-robin order can bias the final layers toward the last class seen
- No convergence signal — runs all 15 epochs regardless

**Expected behaviour**
Typically reaches ~70–85% training accuracy. Convergence is noisy epoch-to-epoch.

---

### 1.2 Momentum SGD + LR Decay + Shuffle — `main_tinyml.cpp`

**How it works**
Same backprop as SGD but adds:
- A velocity buffer per weight: `v = β*v - lr*grad`, `w += v`
- Learning rate halved every 10 epochs
- Sample visit order shuffled each epoch with Fisher-Yates

**Parameters**
- Samples per class: 60 (50% more data)
- Epochs: 30
- LR: 0.05 → 0.025 → 0.0125
- Momentum β: 0.9

**Pros**
- Momentum smooths gradient noise, escapes shallow local minima
- LR decay lets it fine-tune after initial fast convergence
- Shuffling removes class-ordering bias
- More data and epochs = better generalisation

**Cons**
- Memory: needs velocity buffer for every weight (332 extra floats ≈ 1.3 KB)
- Longer collection phase (60 samples/class = 240 total)
- More epochs means longer training time on-device

**Expected behaviour**
Usually converges faster than vanilla SGD despite more epochs.
Training accuracy typically 85–95%.

---

### 1.3 Adam Optimizer — `main_adam.cpp`

**How it works**
Adam maintains two moment estimates per weight:
- `m = β1*m + (1-β1)*grad`  (first moment — like momentum)
- `v = β2*v + (1-β2)*grad²` (second moment — tracks per-weight gradient magnitude)
- Bias-corrected update: `w -= lr * (m / √v + ε)`

This gives each weight its own effective learning rate, automatically larger for
rarely-updated weights and smaller for frequently-updated ones.

**Parameters**
- Samples per class: 40
- Epochs: 25
- LR: 0.001
- β1: 0.9, β2: 0.999, ε: 1e-8

**Pros**
- Adaptive per-weight LR — no manual LR tuning needed
- Usually best convergence speed and final accuracy of the three neural net strategies
- Robust to sparse gradients and noisy sensor data

**Cons**
- Memory: two buffers per weight (m and v) = 664 extra floats ≈ 2.6 KB
- Slightly more computation per step (extra multiply/divide per weight)
- Can overfit small datasets if epochs are too high

**Expected behaviour**
Best training accuracy of the three neural net approaches, likely 90–98%.
Loss curve is noticeably smoother than SGD.

---

### 1.4 k-Nearest Neighbours — `main_knn.cpp`

**How it works**
Classical ML — no neural network, no backprop.
"Training" is just storing all collected samples in RAM.
Inference finds the k=5 closest stored samples by Euclidean distance
and takes a majority class vote.

**Parameters**
- Samples per class: 40
- k: 5
- No epochs, no LR — nothing to tune

**Pros**
- Zero training time (instant)
- Fully deterministic
- No hyperparameter sensitivity
- Easy to understand and debug

**Cons**
- Inference scales with dataset size O(n) — gets slower as you add samples
- All samples must stay in RAM; power cycle loses the model
- Doesn't aggregate with FL meaningfully (sends class centroids as a stand-in)
- "Training accuracy" is artificially high (queries its own training set)
- No generalisation beyond seen examples

**Expected behaviour**
Training accuracy close to 100% (same-set evaluation).
Inference quality depends heavily on how consistent the sensor readings are.
Struggles more than neural nets when classes have overlapping feature distributions.

**FL note**
Since k-NN has no weight vector, the upload packs per-class feature centroids
(mean of each class's stored samples) into the TOTAL_WEIGHTS float array to keep
the server protocol intact. The server will aggregate these but the result is not
a valid k-NN model — it's only useful for tracking participation in rounds.

---

## 2. Inference Strategies

These control how a trained model (or stored samples for k-NN) produces a
prediction from live sensor data.

---

### 2.1 Single-Sample (current, all files)

**How it works**
Read one MPU6050 sample → forward pass → argmax of softmax output → print class.

**Pros**
- Lowest latency (~300ms loop)
- Simplest to implement

**Cons**
- Very sensitive to sensor noise — one bad reading flips the class
- Output flickers rapidly during activity transitions
- No way to express uncertainty

**Best for:** quick testing and debugging

---

### 2.2 Windowed Majority Vote (not yet implemented)

**How it works**
Collect a rolling window of N predictions (e.g. 5).
Output the class that appears most often in the window.
Window shifts by 1 each step (slide, don't reset).

**Parameters to tune**
- Window size N: 3–10. Larger = more stable but more latency.

**Pros**
- Dramatically reduces flickering from noise spikes
- No extra model cost — just stores N recent predictions
- Easy to implement

**Cons**
- Adds N×300ms latency (e.g. N=5 → ~1.5s before first stable output)
- Slow to react to sudden activity changes

**Best for:** deployed inference where stability matters more than reaction speed

---

### 2.3 Confidence Thresholding (not yet implemented)

**How it works**
Run the forward pass. If the highest softmax probability is below a threshold
(e.g. 0.70), output "UNKNOWN" instead of the predicted class.

**Parameters to tune**
- Threshold: 0.5–0.9. Higher = more rejections but fewer wrong predictions.

**Pros**
- Avoids confidently wrong predictions during transitions
- Useful signal for data quality — lots of UNKNOWNs means the model or sensor needs attention

**Cons**
- Doesn't work for k-NN (confidence is just vote fraction, not well-calibrated)
- Threshold is dataset-dependent, needs tuning per deployment

**Best for:** any real deployment where unknown/uncertain state is acceptable output

---

### 2.4 Temporal Smoothing / EMA (not yet implemented)

**How it works**
Instead of argmax on raw softmax output, maintain an exponential moving average
of the output probability vector across frames:
`smoothed = α * smoothed + (1-α) * current_output`
Then argmax on the smoothed vector.

**Parameters to tune**
- α (smoothing factor): 0.7–0.95. Higher = smoother but slower to change.

**Pros**
- Smooth, stable class output with no hard window boundary
- Reacts proportionally to sustained changes (not just sudden spikes)
- Very low memory — just OUTPUT_DIM extra floats

**Cons**
- Slow to react to instantaneous activity changes
- α needs tuning
- Doesn't help with fundamentally wrong predictions, only with noise

**Best for:** continuous activity monitoring where smooth transitions are important

---

### 2.5 Distance-Weighted k-NN (not yet implemented, k-NN only)

**How it works**
Instead of equal votes from all k neighbours, each neighbour's vote is
weighted by 1/distance. Closer neighbours have more influence.

**Pros**
- More accurate than plain majority vote, especially near class boundaries
- Same O(n) complexity as standard k-NN

**Cons**
- If a neighbour has distance ≈ 0 it dominates everything (need a floor)
- Slightly more computation

**Best for:** k-NN inference where classes have similar densities but uneven distances

---

## 3. FL Aggregation Strategies (Server)

These control how the server combines weight updates from multiple clients
into a new global model.

---

### 3.1 FedAvg — weighted average (current, `FL_Server 1.py`)

**How it works**
Each client sends its local weights and the number of samples it trained on.
The server computes a weighted average:
`global_weight = Σ (client_weight_i × n_samples_i) / Σ n_samples_i`

Applied layer by layer across all 332 weights.

**Parameters**
- `--clients N`: how many client updates to collect before aggregating (default 1)

**Pros**
- Provably converges under IID data assumptions
- Sample-weighted so clients with more data have more influence
- Simple and well-understood — the standard FL baseline

**Cons**
- Sensitive to non-IID data (if each ESP32 only sees certain activities, the
  average can be worse than any individual client)
- No protection against a bad/poisoned update dragging the global model down
- Single-round aggregation — doesn't do multiple passes per round

**Current behaviour**
With `--clients 1` (default), aggregation happens after every single client update.
This is effectively just replacing the global model with the client's model each round,
weighted average doesn't change anything with one client.
Set `--clients 2+` for true multi-client averaging.

---

### 3.2 FedAvg with Equal Weighting (not yet implemented)

**How it works**
Same as current FedAvg but ignores n_samples — every client contributes equally
regardless of how many samples it collected.
`global_weight = (1/N) * Σ client_weight_i`

**When to use**
When you don't trust n_samples to be accurate, or when you want each device
to have equal say regardless of data volume.

**Pros**
- Simpler
- Prevents one high-sample client from dominating

**Cons**
- A client that trained on 10 noisy samples has the same weight as one with 100 good ones

---

### 3.3 FedMedian (not yet implemented)

**How it works**
Instead of averaging, take the coordinate-wise median of all client weight vectors.
For each of the 332 weights, sort the values from all clients and take the middle one.

**Pros**
- Robust to outliers — one very bad client update doesn't drag the model far
- Better than FedAvg when clients have heterogeneous data or some are noisy

**Cons**
- Requires all client updates before computing (can't stream)
- Slower to compute than average
- Median of good updates is slightly worse than average of good updates

**Best for:** multi-client setups where you can't trust all clients equally

---

### 3.4 FedProx (not yet implemented)

**How it works**
Adds a proximal term to the client's local loss during training:
`loss_total = loss_CE + (μ/2) * ||w - w_global||²`

This penalises the client's weights from drifting too far from the global model,
which helps convergence under non-IID data.

**Parameters**
- μ (proximal strength): 0.01–0.1. Higher = weights stay closer to global model.

**Pros**
- Better convergence than FedAvg on non-IID data
- Reduces client drift across heterogeneous devices

**Cons**
- Requires a code change on the client side (ESP32 training loop), not just the server
- μ needs tuning
- Slightly more computation per training step

**Best for:** multi-ESP32 setup where different devices collect different activity distributions

---

## 4. Experiment Comparison Matrix

| File | Optimizer | Samples/class | Epochs | Extra memory | FL upload |
|---|---|---|---|---|---|
| main_sgd.cpp | Vanilla SGD | 40 | 15 | none | weights |
| main_tinyml.cpp | Momentum SGD | 60 | 30 | +332 floats (velocity) | weights |
| main_adam.cpp | Adam | 40 | 25 | +664 floats (m+v) | weights |
| main_knn.cpp | None (k-NN) | 40 | none | stored samples | centroids |

| Inference strategy | Latency | Stability | Implemented |
|---|---|---|---|
| Single-sample | ~300ms | low | yes (all files) |
| Windowed majority vote | N×300ms | high | no |
| Confidence threshold | ~300ms | medium | no |
| Temporal EMA | ~300ms | high | no |
| Distance-weighted k-NN | ~300ms | medium | no (k-NN only) |

| Aggregation | Multi-client robust | Non-IID robust | Implemented |
|---|---|---|---|
| FedAvg weighted | yes | no | yes (server) |
| FedAvg equal weight | yes | no | no |
| FedMedian | yes | yes | no |
| FedProx | yes | yes | no (needs client change) |

---

## 5. Recommended Experiment Order

1. Run all four training files with `--clients 1`, note training accuracy and loss curves
2. Flash each trained model and compare live inference stability (all using single-sample)
3. Add windowed majority vote to the best-performing training strategy, compare inference
4. Move to `--clients 2` (two ESP32s), compare FedAvg weighted vs equal weighting
5. If non-IID data is suspected (devices collecting different activity mixes), try FedMedian
6. If client drift is visible across rounds, add FedProx proximal term to training loop
