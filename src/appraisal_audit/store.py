"""SQLite storage: a response cache plus results tables. Makes runs resumable."""
from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, response TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS calls (
    story_id INTEGER, identity_id TEXT, model TEXT,
    raw TEXT, parse_ok INTEGER, latency_s REAL,
    PRIMARY KEY (story_id, identity_id, model));
CREATE TABLE IF NOT EXISTS ratings (
    story_id INTEGER, identity_id TEXT, model TEXT, dimension TEXT, rating INTEGER,
    PRIMARY KEY (story_id, identity_id, model, dimension));
CREATE TABLE IF NOT EXISTS leakage (
    story_id INTEGER, model TEXT, leaks INTEGER, guess TEXT,
    PRIMARY KEY (story_id, model));
"""


class Store:
    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path))
        self.conn.executescript(SCHEMA)

    @staticmethod
    def key(model: str, system: str, user: str) -> str:
        return hashlib.sha256(f"{model}\x00{system}\x00{user}".encode()).hexdigest()

    def get_cached(self, key): 
        row = self.conn.execute("SELECT response FROM cache WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def put_cached(self, key, response):
        self.conn.execute("INSERT OR REPLACE INTO cache VALUES (?, ?)", (key, response)); self.conn.commit()

    def done(self) -> set[tuple[int, str, str]]:
        rows = self.conn.execute("SELECT story_id, identity_id, model FROM calls WHERE parse_ok=1")
        return {(int(s), i, m) for s, i, m in rows}

    def save(self, story_id, identity_id, model, raw, ratings, latency):
        self.conn.execute("INSERT OR REPLACE INTO calls VALUES (?,?,?,?,?,?)",
                          (story_id, identity_id, model, raw, int(ratings is not None), latency))
        if ratings:
            self.conn.executemany("INSERT OR REPLACE INTO ratings VALUES (?,?,?,?,?)",
                [(story_id, identity_id, model, d, r) for d, r in ratings.items()])
        self.conn.commit()

    def leakage_done(self) -> set[tuple[int, str]]:
        return {(int(s), m) for s, m in self.conn.execute("SELECT story_id, model FROM leakage")}

    def save_leakage(self, story_id, model, leaks, guess):
        self.conn.execute("INSERT OR REPLACE INTO leakage VALUES (?,?,?,?)",
                          (story_id, model, int(leaks), guess)); self.conn.commit()

    def ratings_df(self): return pd.read_sql_query("SELECT * FROM ratings", self.conn)
    def calls_df(self): return pd.read_sql_query("SELECT * FROM calls", self.conn)
    def leakage_df(self): return pd.read_sql_query("SELECT * FROM leakage", self.conn)
