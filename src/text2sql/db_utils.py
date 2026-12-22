"""SQLite helpers for executing predicted and gold SQL safely (Phase 1).

Everything that runs SQL against a Spider database goes through `execute()`, so the
evaluation harness, the self-correction loop (Phase 4) and the Gradio demo (Phase 6)
all run queries the same way.

Safety:
    - Databases are opened read-only (URI `mode=ro`): a model-generated DROP / UPDATE
      fails with "attempt to write a readonly database" instead of changing the benchmark.
    - Every query has a wall-clock timeout (sqlite3 progress handler) and a row cap, so a
      runaway cross join or infinite recursive CTE can't hang the run or eat all RAM.
    - Text that isn't valid UTF-8 (a few Spider DBs have some) is decoded with
      replacement characters instead of crashing.

Failures are classified into categories used in error analysis: see ERROR_CATEGORIES.

Schema introspection for prompts: `get_schema_ddl()` returns the database's CREATE TABLE
statements (types, primary and foreign keys) exactly as stored in sqlite_master.
"""

from __future__ import annotations

import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPIDER_DIR = ROOT / "data" / "raw" / "spider"

DEFAULT_TIMEOUT_S = 30.0
DEFAULT_MAX_ROWS = 100_000

ERROR_CATEGORIES = (
    "empty_prediction",   # the model produced no SQL at all
    "syntax_error",       # not valid SQL
    "no_such_table",      # invented / misspelled table
    "no_such_column",     # invented / misspelled column
    "ambiguous_column",   # column exists in several joined tables, needs a T1./T2. prefix
    "timeout",            # ran longer than the time limit
    "too_many_rows",      # returned more rows than the cap (almost always a bad join)
    "other_error",        # anything else (write attempt, multiple statements, bad function...)
)


@dataclass
class ExecResult:
    """Outcome of running one query: rows on success, or an error message + category."""

    rows: list[tuple] | None
    error: str | None = None
    category: str | None = None
    elapsed_s: float = 0.0

    @property
    def ok(self) -> bool:
        return self.error is None


def db_path(db_id: str, spider_dir: Path = SPIDER_DIR, test: bool = False) -> Path:
    """Path of a Spider database: <spider_dir>/database/<db_id>/<db_id>.sqlite (test_database/ for test)."""
    return Path(spider_dir) / ("test_database" if test else "database") / db_id / f"{db_id}.sqlite"


def connect_readonly(path: Path | str) -> sqlite3.Connection:
    """Open a SQLite file read-only. Raises FileNotFoundError if it does not exist."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"database not found: {path}")
    con = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    con.text_factory = lambda b: b.decode("utf-8", errors="replace")
    return con


def get_schema_ddl(path: Path | str) -> str:
    """The CREATE TABLE statements of a database (internal sqlite_* tables excluded), one per paragraph."""
    con = connect_readonly(path)
    try:
        rows = con.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND sql IS NOT NULL "
            "AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
    finally:
        con.close()
    return "\n\n".join(clean_sql(sql) + ";" for (sql,) in rows)


def get_columns(path: Path | str) -> dict[str, list[str]]:
    """Table name -> column names, both as spelled in the database."""
    con = connect_readonly(path)
    try:
        rows = con.execute(
            "SELECT m.name, c.name FROM sqlite_master AS m JOIN pragma_table_info(m.name) AS c "
            "WHERE m.type = 'table' AND m.name NOT LIKE 'sqlite_%' ORDER BY m.rowid, c.cid"
        ).fetchall()
    finally:
        con.close()
    columns: dict[str, list[str]] = {}
    for table, column in rows:
        columns.setdefault(table, []).append(column)
    return columns


def classify_error(message: str) -> str:
    """Map a SQLite error message to one of ERROR_CATEGORIES."""
    m = message.lower()
    if "interrupted" in m:
        return "timeout"
    if "no such table" in m:
        return "no_such_table"
    if "no such column" in m:
        return "no_such_column"
    if "ambiguous column" in m:
        return "ambiguous_column"
    if "syntax error" in m or "incomplete input" in m or "unrecognized token" in m:
        return "syntax_error"
    return "other_error"


def clean_sql(sql: str | None) -> str:
    """Strip whitespace and trailing semicolons."""
    return re.sub(r"[\s;]+$", "", (sql or "").strip())


def execute(
    path: Path | str,
    sql: str | None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> ExecResult:
    """Run one SQL query read-only, with a time limit and a row cap. Never raises for bad SQL."""
    sql = clean_sql(sql)
    if not sql:
        return ExecResult(None, "empty prediction", "empty_prediction")

    start = time.perf_counter()
    deadline = start + timeout_s
    con = connect_readonly(path)
    # SQLite calls this every 10k VM instructions; returning 1 aborts the query ("interrupted").
    con.set_progress_handler(lambda: int(time.perf_counter() > deadline), 10_000)
    try:
        rows = con.execute(sql).fetchmany(max_rows + 1)
    except (sqlite3.Error, sqlite3.Warning, ValueError) as e:
        msg = str(e) or type(e).__name__
        return ExecResult(None, msg, classify_error(msg), time.perf_counter() - start)
    finally:
        con.close()

    elapsed = time.perf_counter() - start
    if len(rows) > max_rows:
        return ExecResult(None, f"returned more than {max_rows:,} rows", "too_many_rows", elapsed)
    return ExecResult([tuple(r) for r in rows], elapsed_s=elapsed)
