"""Derived SQLite index (not authoritative; rebuildable with 'merkletape reindex')."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from merkletape.core.canonical import CanonicalizationError, loads
from merkletape.core.store.bundle import DirBundle
from merkletape.core.store.jsonl import split_lines

SCHEMA = """
CREATE TABLE events (
  run_id TEXT, seq INTEGER, event_hash TEXT, event_type TEXT, actor_name TEXT,
  call_id TEXT, side_effect_class TEXT, byte_offset INTEGER,
  PRIMARY KEY (run_id, seq)
);
CREATE TABLE runs (
  run_id TEXT PRIMARY KEY, parent_run_id TEXT, fork_seq INTEGER, root_hash TEXT, status TEXT
);
CREATE TABLE forks (
  child_run_id TEXT PRIMARY KEY, source_event_hash TEXT, intervention_digest TEXT
);
"""


def reindex(bundle: DirBundle) -> Path:
    path = bundle.path / "index.sqlite"
    if path.exists():
        path.unlink()
    con = sqlite3.connect(path)
    try:
        con.executescript(SCHEMA)
        for run_id in bundle.run_ids():
            data = bundle.events_bytes(run_id) or b""
            offset = 0
            status = None
            fork = None
            for line in split_lines(data).lines:
                try:
                    env = loads(line)
                except CanonicalizationError:
                    break
                actor = env.get("actor") or {}
                con.execute(
                    "INSERT OR REPLACE INTO events VALUES (?,?,?,?,?,?,?,?)",
                    (
                        run_id,
                        env.get("seq"),
                        env.get("event_hash"),
                        env.get("event_type"),
                        actor.get("name"),
                        actor.get("call_id"),
                        env.get("side_effect_class"),
                        offset,
                    ),
                )
                if env.get("fork_origin"):
                    fork = env["fork_origin"]
                if env.get("event_type") == "RUN_END":
                    status = (env.get("payload") or {}).get("status")
                offset += len(line) + 1
            manifest = bundle.manifest(run_id) or {}
            con.execute(
                "INSERT INTO runs VALUES (?,?,?,?,?)",
                (
                    run_id,
                    fork["source_run_id"] if fork else None,
                    fork["source_seq"] if fork else None,
                    manifest.get("root_hash"),
                    status,
                ),
            )
            if fork:
                con.execute(
                    "INSERT INTO forks VALUES (?,?,?)",
                    (run_id, fork["source_event_hash"], fork["intervention_digest"]),
                )
        con.commit()
    finally:
        con.close()
    return path
