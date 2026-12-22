"""Reward for GRPO (Phase 5): run the generated SQL and compare its result with the gold result.

    1.0   the result matches the gold result (same rules as evaluate.py)
    0.2   the SQL runs but the result is different
    0.0   SQLite refuses to run it, it is too slow, or the answer was cut off before it ended

The small step for SQL that runs gives the model something to learn from questions where no
attempt is right yet. It is far below 1.0, so an easy query that always runs never pays off.

Two things keep the reward honest:
    - Questions whose gold result is empty, or only zeros / NULLs, are not used for training
      (is_trivial): many wrong queries return "nothing" too and would be rewarded for it. This
      removes all of train_others.json, whose databases have tables but no rows.
    - Upper/lower case of filter values is corrected first (value_fix), as in the final pipeline.
      The model never sees the data, so it could only learn 'dog' vs 'Dog' by memorising.

No GPU and no model here; used by train_grpo.py on Spider train questions only.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Callable

from text2sql.db_utils import SPIDER_DIR, db_path, execute, get_columns
from text2sql.evaluate import has_order_by, results_match
from text2sql.prompts import extract_sql
from text2sql.value_fix import fix_value_case

REWARD_CORRECT, REWARD_RUNS, REWARD_ERROR = 1.0, 0.2, 0.0
TIMEOUT_S = 2.0
MAX_ROWS = 10_000


def is_trivial(rows: list[tuple]) -> bool:
    """No rows, or nothing but zeros, NULLs and empty strings: too easy to match by accident."""
    return all(v in (0, None, "") for row in rows for v in row)


def score_sql(sql: str, gold_sql: str, gold_rows: list[tuple], db_file: Path,
              columns: dict[str, list[str]]) -> float:
    fixed, _ = fix_value_case(sql, db_file, columns)
    result = execute(db_file, fixed, TIMEOUT_S, MAX_ROWS)
    if not result.ok:
        return REWARD_ERROR
    return REWARD_CORRECT if results_match(gold_rows, result.rows, has_order_by(gold_sql)) else REWARD_RUNS


def make_execution_reward(spider_dir: Path = SPIDER_DIR, end_tokens: set[int] | None = None) -> Callable:
    """The reward function for trl's GRPOTrainer. The dataset needs the columns db_id and gold_sql.

    With end_tokens, an answer whose last token is not one of them never finished and scores 0.
    """
    columns: dict[str, dict] = {}
    gold: dict[tuple[str, str], list[tuple]] = {}

    def execution_reward(completions, db_id, gold_sql, completion_ids=None, log_metric=None, **_) -> list[float]:
        rewards, seen = [], {}  # attempts at one question are often identical: run each SQL once
        for k, (completion, db, gold_query) in enumerate(zip(completions, db_id, gold_sql, strict=True)):
            if end_tokens and completion_ids is not None and not end_tokens.intersection(completion_ids[k][-1:]):
                rewards.append(REWARD_ERROR)
                continue
            text = completion if isinstance(completion, str) else completion[-1]["content"]
            sql, db_file = extract_sql(text), db_path(db, spider_dir)
            if db not in columns:
                columns[db] = get_columns(db_file)
            if (db, gold_query) not in gold:
                gold[db, gold_query] = execute(db_file, gold_query).rows
            key = (db, gold_query, sql)
            if key not in seen:
                seen[key] = score_sql(sql, gold_query, gold[db, gold_query], db_file, columns[db])
            rewards.append(seen[key])
        if log_metric is not None:
            n = Counter(rewards)
            log_metric("sql_correct", n[REWARD_CORRECT] / len(rewards))
            log_metric("sql_runs", 1 - n[REWARD_ERROR] / len(rewards))
        return rewards

    return execution_reward
