"""
Federated Learning Server
Usage:
  python server.py
  python server.py --clients 3 --port 5000
"""
import argparse
import threading
import numpy as np
from collections import defaultdict
from flask import Flask, request, jsonify

from config import TOTAL_WEIGHTS, INPUT_DIM, HIDDEN1, HIDDEN2, OUTPUT_DIM, LAYER_SHAPES
from aggregation import get_strategy, STRATEGIES, STRATEGY_DESCRIPTIONS
from database import (
    init_db, upsert_client, store_client_update,
    store_global_model, get_all_client_updates,
    get_clients, get_rounds, get_latest_round_number,
    log_event, store_aggregation_contributions
)

parser = argparse.ArgumentParser()
parser.add_argument("--clients",  type=int, default=1)
parser.add_argument("--port",     type=int, default=5000)
parser.add_argument("--strategy", type=str, default="fedavg",
                    choices=list(["fedavg", "simple_avg", "median", "trimmed_mean", "momentum"]),
                    help="Aggregation strategy (default: fedavg)")
args = parser.parse_args()

app = Flask(__name__)
init_db()

lock           = threading.Lock()
MIN_CLIENTS    = args.clients
round_number   = get_latest_round_number()
pending        = defaultdict(list)
active_strategy: str = args.strategy

# ── init global weights ──────────────────────────────────────────────────────
def _init_weights_flat() -> np.ndarray:
    rng = np.random.default_rng(42)
    layers = []
    for shape in LAYER_SHAPES:
        if len(shape) == 2:
            fan_in, fan_out = shape
            limit = np.sqrt(6 / (fan_in + fan_out))
            layers.append(rng.uniform(-limit, limit, shape))
        else:
            layers.append(np.zeros(shape))
    return np.concatenate([l.flatten() for l in layers])

from database import get_global_model
_stored = get_global_model()
global_weights_flat: np.ndarray = _stored if _stored is not None else _init_weights_flat()


# ── helpers ───────────────────────────────────────────────────────────────────
def _parse_incoming_weights(raw) -> np.ndarray | None:
    """Accept flat list or nested list; always return 1-D ndarray."""
    if isinstance(raw, list):
        flat = []
        for item in raw:
            if isinstance(item, list):
                flat.extend(item)
            else:
                flat.append(item)
        arr = np.array(flat, dtype=float)
        if arr.size == TOTAL_WEIGHTS:
            return arr
    return None


# ── routes ────────────────────────────────────────────────────────────────────
@app.route("/model", methods=["GET"])
def get_model():
    client_id = request.args.get("client_id", request.remote_addr)
    with lock:
        rn = round_number
        weights = global_weights_flat.tolist()

    # track new vs returning client pulling weights
    known = [c["client_id"] for c in get_clients()]
    is_new = client_id not in known
    upsert_client(client_id)
    log_event(
        "new_client" if is_new else "model_pulled",
        client_id=client_id,
        round_number=rn,
        detail=f"pulled global model at round {rn}"
    )
    return jsonify({"round": rn, "weights": weights})


@app.route("/status", methods=["GET"])
def status():
    with lock:
        pend = {k: len(v) for k, v in pending.items()}
    return jsonify({
        "global_round":    round_number,
        "pending_updates": pend,
        "min_clients":     MIN_CLIENTS,
        "total_weights":   TOTAL_WEIGHTS,
        "strategy":        active_strategy,
    })


@app.route("/strategy", methods=["GET"])
def get_strategy_info():
    return jsonify({
        "active":      active_strategy,
        "available":   STRATEGY_DESCRIPTIONS,
    })


@app.route("/strategy", methods=["POST"])
def set_strategy():
    global active_strategy
    data = request.get_json(force=True)
    name = data.get("strategy", "")
    if name not in STRATEGIES:
        return jsonify({"error": f"Unknown strategy. Choose from: {list(STRATEGIES.keys())}"}), 400
    with lock:
        active_strategy = name
    print(f"[Strategy] switched to '{name}'")
    log_event("strategy_changed", detail=f"strategy set to {name}")
    return jsonify({"strategy": active_strategy})


@app.route("/update", methods=["POST"])
def receive_update():
    global global_weights_flat, round_number

    data = request.get_json(force=True)
    if not data or "weights" not in data:
        return jsonify({"error": "missing weights"}), 400

    client_id    = data.get("client_id", "unknown")
    client_round = data.get("round", 0)
    n_samples    = data.get("n_samples", 1)
    accuracy     = data.get("accuracy")
    loss         = data.get("loss")
    class_counts = data.get("class_counts")

    flat = _parse_incoming_weights(data["weights"])
    if flat is None:
        return jsonify({"error": f"expected {TOTAL_WEIGHTS} weights"}), 400

    upsert_client(client_id)
    store_client_update(client_round, client_id, n_samples, flat,
                        accuracy=accuracy, loss=loss, class_counts=class_counts)

    log_event(
        "update_received",
        client_id=client_id,
        round_number=client_round,
        detail=f"{n_samples} samples | acc={accuracy} | loss={loss}"
    )
    print(f"[Round {client_round}] {client_id} — {n_samples} samples")

    with lock:
        pending[client_round].append((client_id, flat, n_samples))
        count = len(pending[client_round])

    if count >= MIN_CLIENTS:
        with lock:
            updates = pending.pop(client_round, [])
            if updates:
                old = global_weights_flat.copy()
                strategy_fn = get_strategy(active_strategy)
                global_weights_flat, contributions = strategy_fn(
                    updates, current_global=old
                )
                round_number += 1
                store_global_model(round_number, global_weights_flat, strategy=active_strategy)
                store_aggregation_contributions(round_number, contributions)
                node_names = ", ".join(c["client_id"] for c in contributions)
                log_event(
                    "aggregation_done",
                    round_number=round_number,
                    detail=f"strategy={active_strategy} | nodes=[{node_names}] | client_round={client_round}"
                )
                print(f"✓ [{active_strategy}] round {client_round} → global {round_number}  nodes=[{node_names}]")

    return jsonify({"status": "ok", "global_round": round_number})


@app.route("/history", methods=["GET"])
def history():
    rounds = get_rounds()
    return jsonify(rounds)


@app.route("/clients", methods=["GET"])
def clients():
    return jsonify(get_clients())


if __name__ == "__main__":
    print(f"FL Server  |  model {INPUT_DIM}→{HIDDEN1}→{HIDDEN2}→{OUTPUT_DIM}  |  {TOTAL_WEIGHTS} weights")
    print(f"Waiting for {MIN_CLIENTS} client(s) per round  |  port {args.port}")
    print(f"Aggregation strategy: {active_strategy}")
    app.run(host="0.0.0.0", port=args.port, debug=False)
