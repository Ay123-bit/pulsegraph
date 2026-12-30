"""SQLite feature store for reproducible synthetic transaction analysis."""
from __future__ import annotations

import sqlite3
from typing import Any


def open_store(rows: list[dict[str, Any]]) -> sqlite3.Connection:
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    db.execute("""CREATE TABLE transactions (
        transaction_id TEXT PRIMARY KEY, minute INTEGER NOT NULL, sender TEXT NOT NULL,
        receiver TEXT NOT NULL, amount REAL NOT NULL, device TEXT NOT NULL, ip TEXT NOT NULL
    )""")
    # Keep evaluation labels in a separate table so feature queries cannot accidentally use them.
    db.execute("CREATE TABLE evaluation_labels (transaction_id TEXT PRIMARY KEY, label INTEGER NOT NULL)")
    db.executemany("INSERT INTO transactions VALUES (:transaction_id,:minute,:sender,:receiver,:amount,:device,:ip)", rows)
    db.executemany("INSERT INTO evaluation_labels VALUES (:transaction_id,:label)", rows)
    db.execute("CREATE INDEX idx_tx_sender_minute ON transactions(sender, minute)")
    db.execute("CREATE INDEX idx_tx_device ON transactions(device)")
    db.execute("CREATE INDEX idx_tx_ip ON transactions(ip)")
    return db


def account_activity(db: sqlite3.Connection, account: str) -> dict[str, Any]:
    """Return an allowlisted, aggregate view; never accepts arbitrary SQL from a model."""
    row = db.execute("""SELECT COUNT(*) AS outgoing_count, COALESCE(SUM(amount),0) AS outgoing_total,
        COUNT(DISTINCT device) AS devices_used, COUNT(DISTINCT ip) AS ips_used
        FROM transactions WHERE sender = ?""", (account,)).fetchone()
    incoming = db.execute("SELECT COUNT(*) FROM transactions WHERE receiver = ?", (account,)).fetchone()[0]
    return {"account": account, "outgoing_count": row["outgoing_count"],
            "incoming_count": incoming, "outgoing_total": round(row["outgoing_total"], 2),
            "distinct_devices": row["devices_used"], "distinct_ips": row["ips_used"],
            "scope": "Synthetic demo data; aggregate review context only."}


def dataset_profile(db: sqlite3.Connection) -> dict[str, Any]:
    tx = db.execute("SELECT COUNT(*) AS n, MIN(minute) AS start_minute, MAX(minute) AS end_minute FROM transactions").fetchone()
    labels = db.execute("SELECT label, COUNT(*) AS n FROM evaluation_labels GROUP BY label ORDER BY label").fetchall()
    return {"transactions": tx["n"], "minute_range": [tx["start_minute"], tx["end_minute"]],
            "label_counts_for_evaluation_only": {str(row["label"]): row["n"] for row in labels}}
