import sqlite3
import json
import os
import numpy as np
from datetime import datetime

DB_PATH = os.path.join("data", "fl_history.db")


def get_conn():
    os.makedirs("data", exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_conn()
    c = conn.cursor()
    c.executescript("""
        CREATE TABLE IF NOT EXISTS rounds (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            round_number INTEGER NOT NULL,
            timestamp    TEXT    NOT NULL
        );

        CREATE TABLE IF NOT EXISTS clients (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            client_id TEXT UNIQUE NOT NULL,
            first_seen TEXT NOT NULL,
            last_seen  TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS client_updates (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            round_number INTEGER NOT NULL,
            client_id    TEXT    NOT NULL,
            samples      INTEGER NOT NULL,
            timestamp    TEXT    NOT NULL,
            weights_json TEXT    NOT NULL,
            accuracy     REAL,
            loss         REAL,
            class_counts TEXT
        );

        CREATE TABLE IF NOT EXISTS global_models (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            round_number INTEGER NOT NULL UNIQUE,
            timestamp    TEXT    NOT NULL,
            weights_json TEXT    NOT NULL,
            strategy     TEXT    DEFAULT 'fedavg'
        );

        CREATE TABLE IF NOT EXISTS events (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp    TEXT    NOT NULL,
            event_type   TEXT    NOT NULL,
            client_id    TEXT,
            round_number INTEGER,
            detail       TEXT
        );

        CREATE TABLE IF NOT EXISTS aggregation_contributions (
            id                INTEGER PRIMARY KEY AUTOINCREMENT,
            round_number      INTEGER NOT NULL,
            client_id         TEXT    NOT NULL,
            n_samples         INTEGER NOT NULL,
            weight_fraction   REAL    NOT NULL,
            l2_norm           REAL    NOT NULL,
            contribution_norm REAL    NOT NULL
        );
    """)
    conn.commit()

    # ── migrate existing databases that predate the strategy column ──
    existing_cols = [row[1] for row in c.execute("PRAGMA table_info(global_models)").fetchall()]
    if "strategy" not in existing_cols:
        c.execute("ALTER TABLE global_models ADD COLUMN strategy TEXT DEFAULT 'fedavg'")
        conn.commit()

    conn.close()


def upsert_client(client_id: str):
    conn = get_conn()
    now = datetime.utcnow().isoformat()
    conn.execute("""
        INSERT INTO clients (client_id, first_seen, last_seen)
        VALUES (?, ?, ?)
        ON CONFLICT(client_id) DO UPDATE SET last_seen=excluded.last_seen
    """, (client_id, now, now))
    conn.commit()
    conn.close()


def store_client_update(round_number, client_id, samples, flat_weights: np.ndarray,
                        accuracy=None, loss=None, class_counts=None):
    conn = get_conn()
    now = datetime.utcnow().isoformat()
    conn.execute("""
        INSERT INTO client_updates
            (round_number, client_id, samples, timestamp, weights_json, accuracy, loss, class_counts)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        round_number, client_id, samples, now,
        json.dumps(flat_weights.tolist()),
        accuracy, loss,
        json.dumps(class_counts) if class_counts else None
    ))
    conn.commit()
    conn.close()


def store_global_model(round_number: int, flat_weights: np.ndarray, strategy: str = "fedavg"):
    conn = get_conn()
    now = datetime.utcnow().isoformat()
    conn.execute("""
        INSERT OR REPLACE INTO global_models (round_number, timestamp, weights_json, strategy)
        VALUES (?, ?, ?, ?)
    """, (round_number, now, json.dumps(flat_weights.tolist()), strategy))
    conn.execute("INSERT INTO rounds (round_number, timestamp) VALUES (?, ?)", (round_number, now))
    conn.commit()
    conn.close()


def get_global_model(round_number=None) -> np.ndarray | None:
    conn = get_conn()
    if round_number is None:
        row = conn.execute(
            "SELECT weights_json FROM global_models ORDER BY round_number DESC LIMIT 1"
        ).fetchone()
    else:
        row = conn.execute(
            "SELECT weights_json FROM global_models WHERE round_number=?", (round_number,)
        ).fetchone()
    conn.close()
    if row:
        return np.array(json.loads(row["weights_json"]))
    return None


def get_all_client_updates(round_number=None) -> list:
    conn = get_conn()
    if round_number is not None:
        rows = conn.execute(
            "SELECT * FROM client_updates WHERE round_number=? ORDER BY timestamp",
            (round_number,)
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM client_updates ORDER BY round_number, timestamp"
        ).fetchall()
    result = []
    for row in rows:
        d = dict(row)
        d["weights"] = np.array(json.loads(d["weights_json"]))
        d["class_counts"] = json.loads(d["class_counts"]) if d["class_counts"] else {}
        result.append(d)
    conn.close()
    return result


def get_clients() -> list:
    conn = get_conn()
    rows = conn.execute("SELECT * FROM clients ORDER BY client_id").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_rounds() -> list:
    conn = get_conn()
    rows = conn.execute(
        "SELECT r.*, g.strategy FROM rounds r "
        "LEFT JOIN global_models g ON r.round_number = g.round_number "
        "ORDER BY r.round_number"
    ).fetchall()
    conn.close()
    return [dict(row) for row in rows]


def store_aggregation_contributions(round_number: int, contributions: list):
    """Store per-node breakdown for a given aggregation round."""
    conn = get_conn()
    for c in contributions:
        conn.execute("""
            INSERT INTO aggregation_contributions
                (round_number, client_id, n_samples, weight_fraction, l2_norm, contribution_norm)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (round_number, c["client_id"], c["n_samples"],
              c["weight_fraction"], c["l2_norm"], c["contribution_norm"]))
    conn.commit()
    conn.close()


def get_aggregation_contributions(round_number=None) -> list:
    conn = get_conn()
    if round_number is not None:
        rows = conn.execute(
            "SELECT * FROM aggregation_contributions WHERE round_number=? ORDER BY client_id",
            (round_number,)
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM aggregation_contributions ORDER BY round_number, client_id"
        ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def log_event(event_type: str, client_id: str = None, round_number: int = None, detail: str = None):
    """
    event_type: 'model_pulled' | 'update_received' | 'aggregation_done' | 'new_client'
    """
    conn = get_conn()
    now = datetime.utcnow().isoformat()
    conn.execute(
        "INSERT INTO events (timestamp, event_type, client_id, round_number, detail) VALUES (?,?,?,?,?)",
        (now, event_type, client_id, round_number, detail)
    )
    conn.commit()
    conn.close()


def get_events(limit: int = 200) -> list:
    conn = get_conn()
    rows = conn.execute(
        "SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_latest_round_number() -> int:
    conn = get_conn()
    row = conn.execute("SELECT MAX(round_number) as r FROM global_models").fetchone()
    conn.close()
    return row["r"] if row and row["r"] is not None else 0
