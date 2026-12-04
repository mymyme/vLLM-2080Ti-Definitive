"""Private per-attempt terminal usage for the Cilai Responses adapter."""

import logging
import os
import re
import sqlite3
import time
from pathlib import Path

PROFILE = "engine-responses-v1"
ATTEMPT_KEY = "cilai_meter_attempt"
ATTEMPT = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
RETENTION_SECONDS = 7 * 24 * 60 * 60
logger = logging.getLogger(__name__)
_connection = None


def enabled():
    return bool(os.environ.get("CILAI_ENGINE_METER_DB"))


def database():
    global _connection
    path = Path(os.environ["CILAI_ENGINE_METER_DB"])
    pid = os.getpid()
    if _connection is None or _connection[0] != pid:
        if _connection is not None:
            _connection[1].close()
        db = sqlite3.connect(path, isolation_level=None, timeout=2)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=FULL")
        db.executescript("""
            CREATE TABLE IF NOT EXISTS attempts (
                id TEXT PRIMARY KEY, created INTEGER NOT NULL,
                finished INTEGER, reason TEXT, input INTEGER,
                cached INTEGER, output INTEGER
            );
            CREATE INDEX IF NOT EXISTS attempts_created ON attempts(created);
        """)
        _connection = pid, db
    return _connection[1]


def valid_attempt(value):
    return isinstance(value, str) and ATTEMPT.fullmatch(value) is not None


def claim(attempt):
    now = int(time.time())
    db = database()
    db.execute("DELETE FROM attempts WHERE created < ?", (now - RETENTION_SECONDS,))
    return db.execute(
        "INSERT OR IGNORE INTO attempts(id, created) VALUES (?, ?)",
        (attempt, now),
    ).rowcount == 1


def terminal(attempt):
    row = database().execute(
        "SELECT id, finished, reason, input, cached, output FROM attempts WHERE id=?",
        (attempt,),
    ).fetchone()
    if row is None or row["finished"] is None:
        return None
    return {
        "profile": PROFILE,
        "attempt_id": row["id"],
        "reason": row["reason"],
        "finished_at": row["finished"],
        "usage": {field: row[field] for field in ("input", "cached", "output")},
    }


def capture_prefill(request, stats):
    params = request.sampling_params
    if params and (params.extra_args or {}).get(ATTEMPT_KEY) and stats:
        request._cilai_meter_prefill = stats


def record_finished(request):
    params = request.sampling_params
    attempt = (params.extra_args or {}).get(ATTEMPT_KEY) if params else None
    if not enabled() or not valid_attempt(attempt):
        return
    reason = request.get_finished_reason()
    if str(reason) not in {"stop", "length", "abort", "error", "repetition"}:
        return
    stats = getattr(request, "_cilai_meter_prefill", None)
    input_tokens = stats.num_prompt_tokens if stats else 0
    cached_tokens = stats.num_cached_tokens if stats else 0
    output_tokens = request.num_output_tokens
    if not 0 <= cached_tokens <= input_tokens or (output_tokens and not input_tokens):
        logger.error("Invalid Cilai meter counts for attempt %s", attempt)
        return
    try:
        database().execute(
            """UPDATE attempts SET finished=?, reason=?, input=?, cached=?, output=?
               WHERE id=? AND finished IS NULL""",
            (int(time.time()), str(reason), input_tokens, cached_tokens,
             output_tokens, attempt),
        )
    except sqlite3.Error:
        logger.exception("Could not persist Cilai terminal usage for attempt %s", attempt)
