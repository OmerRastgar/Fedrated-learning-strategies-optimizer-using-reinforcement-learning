"""
FL Server Test Script
Simulates multiple ESP32 nodes going through real FL rounds.

Usage:
  python test_clients.py                     # 3 nodes, 5 rounds, 1 node triggers aggregation
  python test_clients.py --nodes 5 --rounds 8 --min-clients 3
  python test_clients.py --host 192.168.1.10 --port 5000

Each simulated node:
  1. Pulls the global model  (GET /model)
  2. "Trains" locally        (adds small random noise to the weights)
  3. Pushes its update       (POST /update)
  Aggregation fires when enough nodes have pushed in a round.
"""

import argparse
import time
import json
import random
import threading
import numpy as np
import urllib.request
import urllib.error

# ── config ────────────────────────────────────────────────────────────────────
TOTAL_WEIGHTS = 332
CLASS_NAMES   = ["STILL", "WALKING", "SHAKING", "TAPPING"]

# Distinct node names that mirror real ESP32 naming
DEFAULT_NODE_NAMES = [
    "ESP32_Alpha",
    "ESP32_Beta",
    "ESP32_Gamma",
    "ESP32_Delta",
    "ESP32_Epsilon",
    "ESP32_Zeta",
]

# ANSI colors for terminal output — one per node
TERM_COLORS = [
    "\033[91m",  # red
    "\033[94m",  # blue
    "\033[93m",  # yellow
    "\033[92m",  # green
    "\033[95m",  # magenta
    "\033[96m",  # cyan
]
RESET  = "\033[0m"
BOLD   = "\033[1m"
GREEN  = "\033[92m"
YELLOW = "\033[93m"
RED    = "\033[91m"
CYAN   = "\033[96m"


# ── helpers ───────────────────────────────────────────────────────────────────
def tag(node_name: str, node_list: list) -> str:
    """Colored [NODE_NAME] tag for terminal output."""
    idx   = node_list.index(node_name) if node_name in node_list else 0
    color = TERM_COLORS[idx % len(TERM_COLORS)]
    return f"{color}[{node_name}]{RESET}"


def http_get(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=10) as r:
        return json.loads(r.read())


def http_post(url: str, payload: dict) -> dict:
    data = json.dumps(payload).encode()
    req  = urllib.request.Request(url, data=data,
                                  headers={"Content-Type": "application/json"},
                                  method="POST")
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read())


def simulate_local_training(weights: list, node_name: str, n_samples: int) -> list:
    """
    Mimic on-device training: add small gradient-like noise to the weights.
    Different nodes get slightly different noise (different local data distributions).
    """
    rng      = np.random.default_rng(abs(hash(node_name)) % (2**32))
    w        = np.array(weights, dtype=float)
    # noise scale varies per node to simulate non-IID data
    scale    = rng.uniform(0.005, 0.03)
    noise    = rng.normal(0, scale, w.shape)
    # simulate a directional bias based on the node (non-IID effect)
    bias_idx = abs(hash(node_name)) % TOTAL_WEIGHTS
    noise[bias_idx:bias_idx + 10] *= 3.0
    return (w + noise).tolist()


def random_class_counts(node_name: str, n_samples: int) -> dict:
    """Non-IID class distribution: each node skews toward different activities."""
    rng    = np.random.default_rng(abs(hash(node_name)) % (2**32))
    # bias one class heavily
    probs  = rng.dirichlet([0.5] * len(CLASS_NAMES))
    counts = (probs * n_samples).astype(int).tolist()
    return {cls: int(cnt) for cls, cnt in zip(CLASS_NAMES, counts)}


def print_weights_summary(weights: list, label: str, color: str = ""):
    arr = np.array(weights)
    print(f"  {color}  weights  mean={arr.mean():.4f}  std={arr.std():.4f}"
          f"  min={arr.min():.4f}  max={arr.max():.4f}  L2={np.linalg.norm(arr):.3f}{RESET}")


def print_separator(char="─", width=70):
    print(f"{CYAN}{char * width}{RESET}")


# ── single node run ───────────────────────────────────────────────────────────
def run_node(node_name: str, node_list: list, base_url: str,
             n_rounds: int, delay: float, results: dict):
    t = tag(node_name, node_list)

    for rnd in range(n_rounds):
        try:
            # ── 1. pull global model ──────────────────────────────────────────
            url  = f"{base_url}/model?client_id={node_name}"
            resp = http_get(url)
            server_round = resp["round"]
            weights      = resp["weights"]

            print(f"{t} Round {rnd+1}/{n_rounds}  ↓ pulled global model"
                  f"  (server round {server_round},  {len(weights)} weights)")
            print_weights_summary(weights, "pulled", TERM_COLORS[node_list.index(node_name) % len(TERM_COLORS)])

            # ── 2. simulate local training ────────────────────────────────────
            n_samples    = random.randint(40, 160)
            new_weights  = simulate_local_training(weights, node_name, n_samples)
            class_counts = random_class_counts(node_name, n_samples)
            accuracy     = round(random.uniform(0.55, 0.95), 4)
            loss         = round(random.uniform(0.1, 1.2), 4)

            delta = np.linalg.norm(np.array(new_weights) - np.array(weights))
            print(f"{t}   trained locally  samples={n_samples}"
                  f"  acc={accuracy}  loss={loss}  Δweights_L2={delta:.4f}")
            print_weights_summary(new_weights, "trained", TERM_COLORS[node_list.index(node_name) % len(TERM_COLORS)])

            # ── 3. push update ────────────────────────────────────────────────
            payload = {
                "client_id":    node_name,
                "round":        server_round,
                "weights":      new_weights,
                "n_samples":    n_samples,
                "accuracy":     accuracy,
                "loss":         loss,
                "class_counts": class_counts,
            }
            push_resp = http_post(f"{base_url}/update", payload)
            new_global_round = push_resp.get("global_round", "?")
            print(f"{t}   ↑ pushed update  →  server global round now = {new_global_round}")

            results[node_name].append({
                "round":         rnd + 1,
                "server_round":  server_round,
                "n_samples":     n_samples,
                "accuracy":      accuracy,
                "loss":          loss,
                "delta_l2":      round(float(delta), 5),
                "class_counts":  class_counts,
            })

        except urllib.error.URLError as e:
            print(f"{t} {RED}ERROR — could not reach server: {e}{RESET}")
            break
        except Exception as e:
            print(f"{t} {RED}ERROR — {e}{RESET}")

        time.sleep(delay + random.uniform(0, delay * 0.5))

    print(f"{t} {GREEN}done — completed {n_rounds} round(s){RESET}")


# ── sequential mode (cleaner output) ─────────────────────────────────────────
def run_sequential(node_names, base_url, n_rounds, delay, results):
    """All nodes take turns, one round at a time. Mirrors how ESP32s queue up."""
    for rnd in range(n_rounds):
        print_separator("═")
        print(f"{BOLD}{YELLOW}  ROUND {rnd+1}/{n_rounds}{RESET}")
        print_separator("═")
        for node_name in node_names:
            run_node_single_round(node_name, node_names, base_url, rnd, results)
            time.sleep(delay)
        # print status after all nodes pushed
        try:
            st = http_get(f"{base_url}/status")
            print(f"\n{CYAN}  ── server status after round {rnd+1} ──{RESET}")
            print(f"     global_round={st['global_round']}"
                  f"  pending={st['pending_updates']}"
                  f"  min_clients={st['min_clients']}")
        except Exception:
            pass
        print()


def run_node_single_round(node_name: str, node_list: list, base_url: str,
                          rnd: int, results: dict):
    t = tag(node_name, node_list)
    try:
        url  = f"{base_url}/model?client_id={node_name}"
        resp = http_get(url)
        server_round = resp["round"]
        weights      = resp["weights"]

        print(f"{t} ↓ pulled  server_round={server_round}  weights[0:3]="
              f"{[round(w,4) for w in weights[:3]]}")

        n_samples    = random.randint(40, 160)
        new_weights  = simulate_local_training(weights, node_name, n_samples)
        class_counts = random_class_counts(node_name, n_samples)
        accuracy     = round(random.uniform(0.55, 0.95), 4)
        loss         = round(random.uniform(0.1, 1.2), 4)
        delta        = float(np.linalg.norm(np.array(new_weights) - np.array(weights)))

        payload = {
            "client_id":    node_name,
            "round":        server_round,
            "weights":      new_weights,
            "n_samples":    n_samples,
            "accuracy":     accuracy,
            "loss":         loss,
            "class_counts": class_counts,
        }
        push_resp = http_post(f"{base_url}/update", payload)
        new_global_round = push_resp.get("global_round", "?")

        print(f"{t} ↑ pushed  samples={n_samples}  acc={accuracy}"
              f"  loss={loss}  Δ={delta:.4f}  → global_round={new_global_round}")

        results.setdefault(node_name, []).append({
            "round":        rnd + 1,
            "server_round": server_round,
            "n_samples":    n_samples,
            "accuracy":     accuracy,
            "loss":         loss,
            "delta_l2":     round(delta, 5),
        })

    except urllib.error.URLError as e:
        print(f"{t} {RED}ERROR — {e}{RESET}")
    except Exception as e:
        print(f"{t} {RED}ERROR — {e}{RESET}")


# ── parallel mode ─────────────────────────────────────────────────────────────
def run_parallel(node_names, base_url, n_rounds, delay, results):
    """All nodes run independently in threads, like real concurrent ESP32s."""
    threads = []
    for name in node_names:
        results[name] = []
        t = threading.Thread(
            target=run_node,
            args=(name, node_names, base_url, n_rounds, delay, results),
            daemon=True,
        )
        threads.append(t)

    print(f"{BOLD}Launching {len(node_names)} nodes in parallel...{RESET}\n")
    for t in threads:
        t.start()
        time.sleep(0.2)   # stagger startup slightly

    for t in threads:
        t.join()


# ── summary ───────────────────────────────────────────────────────────────────
def print_summary(results: dict, node_names: list, base_url: str):
    print_separator("═")
    print(f"{BOLD}{YELLOW}  FINAL SUMMARY{RESET}")
    print_separator("═")

    for i, node_name in enumerate(node_names):
        color = TERM_COLORS[i % len(TERM_COLORS)]
        rounds = results.get(node_name, [])
        if not rounds:
            print(f"{color}[{node_name}]{RESET}  no data")
            continue
        avg_acc  = sum(r["accuracy"] for r in rounds) / len(rounds)
        avg_loss = sum(r["loss"] for r in rounds) / len(rounds)
        tot_samp = sum(r["n_samples"] for r in rounds)
        avg_d    = sum(r["delta_l2"] for r in rounds) / len(rounds)
        print(f"{color}[{node_name}]{RESET}"
              f"  rounds={len(rounds)}"
              f"  total_samples={tot_samp}"
              f"  avg_acc={avg_acc:.4f}"
              f"  avg_loss={avg_loss:.4f}"
              f"  avg_Δ={avg_d:.5f}")

    # server status
    try:
        st = http_get(f"{base_url}/status")
        print_separator()
        print(f"  Server final state:")
        print(f"    global_round = {st['global_round']}")
        print(f"    pending      = {st['pending_updates']}")

        clients = http_get(f"{base_url}/clients")
        print(f"    registered clients ({len(clients)}):")
        for c in clients:
            print(f"      • {c['client_id']}  first={c['first_seen'][:19]}  last={c['last_seen'][:19]}")
    except Exception as e:
        print(f"{RED}  Could not fetch final server status: {e}{RESET}")

    print_separator("═")


# ── entry point ───────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="FL server test — multiple simulated nodes")
    parser.add_argument("--host",        default="127.0.0.1", help="Server host")
    parser.add_argument("--port",        type=int, default=5000)
    parser.add_argument("--nodes",       type=int, default=3,  help="Number of simulated nodes")
    parser.add_argument("--rounds",      type=int, default=5,  help="FL rounds per node")
    parser.add_argument("--delay",       type=float, default=0.5,
                        help="Seconds between rounds (per node)")
    parser.add_argument("--parallel",    action="store_true",
                        help="Run all nodes concurrently (default: sequential)")
    parser.add_argument("--min-clients", type=int, default=None,
                        help="Override how many nodes the server waits for before aggregating "
                             "(informational only — set on server side)")
    args = parser.parse_args()

    base_url   = f"http://{args.host}:{args.port}"
    node_names = DEFAULT_NODE_NAMES[:args.nodes]
    results    = {n: [] for n in node_names}

    print_separator("═")
    print(f"{BOLD}  FL Server Test{RESET}")
    print(f"  Server   : {base_url}")
    print(f"  Nodes    : {', '.join(node_names)}")
    print(f"  Rounds   : {args.rounds} per node")
    print(f"  Mode     : {'parallel (concurrent threads)' if args.parallel else 'sequential (one at a time)'}")
    print_separator("═")
    print()

    # confirm server is reachable
    try:
        st = http_get(f"{base_url}/status")
        print(f"{GREEN}✓ Server reachable{RESET}  global_round={st['global_round']}"
              f"  min_clients={st['min_clients']}")
        if args.min_clients and args.min_clients != st["min_clients"]:
            print(f"{YELLOW}  Note: server expects {st['min_clients']} client(s) per round."
                  f"  You passed --min-clients {args.min_clients} (informational).{RESET}")
        print()
    except urllib.error.URLError:
        print(f"{RED}✗ Cannot reach server at {base_url}{RESET}")
        print(f"  Start it first:  python server.py --clients {args.nodes}")
        return

    if args.parallel:
        run_parallel(node_names, base_url, args.rounds, args.delay, results)
    else:
        run_sequential(node_names, base_url, args.rounds, args.delay, results)

    print_summary(results, node_names, base_url)


if __name__ == "__main__":
    main()
