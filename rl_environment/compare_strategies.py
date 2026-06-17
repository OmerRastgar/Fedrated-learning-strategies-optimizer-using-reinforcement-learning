"""
Grid-search comparison across all training × aggregation × inference combinations.

Modes
-----
--mode grid       Full grid: every training × aggregation × hyperparam combo.
--mode mixed      Heterogeneous clients: each client uses a different training
                  strategy. Tests whether diverse optimisers produce better
                  aggregated models than all clients using the same one.
--mode single-agg Fix one aggregator (--agg), vary all training strategies.
                  Directly answers: "with FedAvg, which training strategy wins?"

Usage
-----
  python -m rl_environment.compare_strategies
  python -m rl_environment.compare_strategies --mode mixed --rounds 20
  python -m rl_environment.compare_strategies --mode single-agg --agg scaffold
  python -m rl_environment.compare_strategies --mode grid --iid false
"""

import argparse
import itertools
import time
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--rounds",  type=int, default=15)
parser.add_argument("--clients", type=int, default=4)
parser.add_argument("--samples", type=int, default=40)
parser.add_argument("--seed",    type=int, default=0)
parser.add_argument("--iid",     type=str, default="true", choices=["true", "false"])
parser.add_argument(
    "--mode", type=str, default="grid",
    choices=["grid", "mixed", "single-agg"],
    help="grid=full search | mixed=heterogeneous clients | single-agg=fix one aggregator",
)
parser.add_argument("--agg", type=str, default="fedavg",
                    help="Aggregator to fix when --mode single-agg")
args = parser.parse_args()

from rl_environment.model import init_weights, forward, accuracy
from rl_environment.sensor import make_dataset, make_client_datasets
from rl_environment.training import TRAINING_STRATEGIES
from rl_environment.aggregation import AGGREGATION_STRATEGIES
from rl_environment.inference import evaluate_all_inference

IID = args.iid == "true"

# ── Pre-generate all data ONCE — identical inputs for every combo ─────────────
_, _, X_test, y_test = make_dataset(
    samples_per_class=args.samples * 2,
    seed=args.seed + 9999,
)
ROUND_DATA = [
    make_client_datasets(
        n_clients=args.clients,
        samples_per_class=args.samples,
        seed=args.seed + r,
        iid=IID,
    )
    for r in range(args.rounds)
]

# ── Hyperparam grid ───────────────────────────────────────────────────────────
TRAIN_CONFIGS = [
    {"lr": 1e-1, "epochs":  5, "batch": 32},
    {"lr": 1e-2, "epochs": 10, "batch": 32},
    {"lr": 1e-2, "epochs": 15, "batch": 64},
    {"lr": 1e-3, "epochs": 15, "batch": 32},
    {"lr": 1e-3, "epochs": 20, "batch": 64},
    {"lr": 1e-3, "epochs": 20, "batch": 128},
    {"lr": 5e-4, "epochs": 20, "batch": 32},
    {"lr": 1e-4, "epochs": 20, "batch": 32},
    {"lr": 1e-4, "epochs": 30, "batch": 64},
]

KNN_AGG_KEYS  = {"fedavg", "simple_avg", "median"}
NEURAL_TRAINS = [k for k in TRAINING_STRATEGIES if k != "knn"]


# ── Build combo list ──────────────────────────────────────────────────────────

def build_combos():
    """
    Returns list of (train_key, agg_key, hp, client_pool).
    client_pool is None for homogeneous runs, a list of strategy names for mixed.
    """
    if args.mode == "grid":
        return [
            (t, a, hp, None)
            for t, a, hp in itertools.product(
                TRAINING_STRATEGIES.keys(),
                AGGREGATION_STRATEGIES.keys(),
                TRAIN_CONFIGS,
            )
            if not (t == "knn" and a not in KNN_AGG_KEYS)
        ]

    if args.mode == "single-agg":
        if args.agg not in AGGREGATION_STRATEGIES:
            raise ValueError(
                f"Unknown --agg '{args.agg}'. "
                f"Choose from: {list(AGGREGATION_STRATEGIES.keys())}"
            )
        return [
            (t, args.agg, hp, None)
            for t, hp in itertools.product(NEURAL_TRAINS, TRAIN_CONFIGS)
        ]

    if args.mode == "mixed":
        # all combinations of 2–min(n_strategies, n_clients) different training strategies
        mixed_pools = []
        max_r = min(len(NEURAL_TRAINS), args.clients)
        for r in range(2, max_r + 1):
            for combo in itertools.combinations(NEURAL_TRAINS, r):
                mixed_pools.append(list(combo))

        return [
            ("MIXED", agg, hp, pool)
            for agg, hp, pool in itertools.product(
                AGGREGATION_STRATEGIES.keys(),
                TRAIN_CONFIGS,
                mixed_pools,
            )
        ]

    raise ValueError(f"Unknown mode: {args.mode}")


combos = build_combos()

print(f"\nMode : {args.mode.upper()}")
if args.mode == "single-agg":
    print(f"Fixed aggregator : {args.agg}")
print(f"Combinations : {len(combos)}")
print(f"Rounds={args.rounds}  Clients={args.clients}  "
      f"Samples/class={args.samples}  IID={IID}  Seed={args.seed}")
print(f"Data: pre-generated once — identical inputs for all combos\n")

results = []
t0 = time.time()

for i, (train_key, agg_key, hp, client_pool) in enumerate(combos):
    # fresh identical model for every combo
    global_w = init_weights(seed=args.seed)

    # assign per-client strategy
    if client_pool is not None:
        client_strategies = [client_pool[c % len(client_pool)] for c in range(args.clients)]
    else:
        client_strategies = [train_key] * args.clients

    for rnd in range(args.rounds):
        client_data = ROUND_DATA[rnd]
        updates     = []

        for c_idx, (X_c, y_c) in enumerate(client_data):
            if len(X_c) == 0:
                continue
            strategy = client_strategies[c_idx]
            train_fn = TRAINING_STRATEGIES[strategy]
            cfg      = {**hp, "seed": args.seed + rnd + c_idx}
            new_w, _ = train_fn(X_c, y_c, global_w.copy(), cfg)
            updates.append((new_w, len(X_c)))

        if not updates:
            continue

        global_w = AGGREGATION_STRATEGIES[agg_key](updates, global_weights=global_w)

    # display label
    train_label = (
        "+".join(dict.fromkeys(client_strategies))
        if client_pool is not None else train_key
    )

    # use closure to capture global_w and train_key correctly per iteration
    def make_model_fn(gw, tk):
        def model_fn(X):
            if tk == "knn":
                from rl_environment.model import INPUT_DIM
                n_classes = 4
                centroids = gw[:n_classes * INPUT_DIM].reshape(n_classes, INPUT_DIM)
                dists = np.array([[np.linalg.norm(x - c) for c in centroids] for x in X])
                proba = np.zeros((len(X), n_classes), dtype=np.float32)
                proba[np.arange(len(X)), np.argmin(dists, axis=1)] = 1.0
                return proba
            return forward(X, gw)
        return model_fn

    inf_results = evaluate_all_inference(X_test, y_test, make_model_fn(global_w, train_key))
    # filter out coverage keys for ranking
    acc_only = {k: v for k, v in inf_results.items() if "coverage" not in k}
    best_inf = max(acc_only, key=acc_only.get)
    best_acc = acc_only[best_inf]

    results.append({
        "train"      : train_label,
        "agg"        : agg_key,
        "lr"         : hp["lr"],
        "epochs"     : hp["epochs"],
        "batch"      : hp["batch"],
        "best_inf"   : best_inf,
        "best_acc"   : best_acc,
        "single_acc" : inf_results.get("single", 0.0),
        "inf_all"    : inf_results,
        "mixed"      : client_pool is not None,
    })

    if (i + 1) % 20 == 0:
        elapsed = time.time() - t0
        print(f"  [{i+1}/{len(combos)}]  {elapsed:.1f}s  "
              f"{train_label}+{agg_key}  acc={best_acc:.3f}")

# ── Ranked results ────────────────────────────────────────────────────────────
results.sort(key=lambda r: r["best_acc"], reverse=True)

W = 98
print(f"\n{'-'*W}")
print(f"{'Rank':<5}{'Training':<28}{'Aggregation':<16}{'LR':<8}"
      f"{'Ep':<5}{'Batch':<7}{'BestInf':<18}{'BestAcc':>8}{'SingleAcc':>10}")
print(f"{'-'*W}")

for rank, r in enumerate(results[:25], 1):
    tag = " *" if r["mixed"] else "  "
    print(f"{rank:<5}{r['train']:<26}{tag}{r['agg']:<16}{r['lr']:<8}"
          f"{r['epochs']:<5}{r['batch']:<7}{r['best_inf']:<18}"
          f"{r['best_acc']:>8.4f}{r['single_acc']:>10.4f}")

print(f"{'-'*W}")
print("* = heterogeneous clients (different training strategies per client)\n")

# ── Mixed vs homogeneous verdict ─────────────────────────────────────────────
mixed_results = [r for r in results if r["mixed"]]
homo_results  = [r for r in results if not r["mixed"]]

if mixed_results and homo_results:
    bm = mixed_results[0]
    bh = homo_results[0]
    delta = bm["best_acc"] - bh["best_acc"]
    verdict = (
        "MIXED WINS — diverse optimisers help aggregation"
        if delta > 0.005 else
        "HOMOGENEOUS WINS — consistency beats diversity here"
        if delta < -0.005 else
        "roughly equal — aggregator tolerates both"
    )
    print(f"Heterogeneous vs Homogeneous:")
    print(f"  Best mixed  : {bm['best_acc']:.4f}  ({bm['train']} + {bm['agg']})")
    print(f"  Best single : {bh['best_acc']:.4f}  ({bh['train']} + {bh['agg']})")
    print(f"  Δ = {delta:+.4f}  →  {verdict}\n")

# ── Top combo full inference breakdown ───────────────────────────────────────
top = results[0]
print(f"Top combination : {top['train']} + {top['agg']}"
      f"  lr={top['lr']}  epochs={top['epochs']}  batch={top['batch']}")
print("Inference strategy breakdown:")
for inf_name, acc in sorted(
    {k: v for k, v in top["inf_all"].items() if "coverage" not in k}.items(),
    key=lambda x: -x[1]
):
    cov     = top["inf_all"].get(f"{inf_name}_coverage", 1.0)
    cov_str = f"  (coverage {cov:.0%})" if cov < 1.0 else ""
    print(f"  {inf_name:<32} {acc:.4f}{cov_str}")

elapsed = time.time() - t0
print(f"\nTotal time: {elapsed:.1f}s  ({len(results)} combinations evaluated)")
