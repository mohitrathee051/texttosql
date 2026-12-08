"""Execution-based evaluation harness for Text-to-SQL (Phase 1).

Job: given a predictions file and a gold split, decide for every example whether the
predicted SQL returns the same result as the gold SQL, and aggregate that into the
metrics that end up in results/ and the README table.

Responsibilities:
    - Load predictions (JSONL: {"id", "db_id", "question", "pred_sql", "raw_output",
      "latency_s", "input_tokens", "output_tokens", "cost_usd"}) and the gold split
      (data/raw/spider/dev.json).
    - Execute gold and predicted SQL via db_utils (read-only, timeout) and compare result
      sets: multiset comparison of rows by default; order-sensitive only when the gold
      query has ORDER BY; tolerant float comparison; column order ignored where safe.
    - Also report exact-set-match-style normalized string match via sqlglot as a
      secondary metric (it under-counts correct SQL, which is why execution is primary).
    - Break down accuracy by Spider hardness (easy / medium / hard / extra, computed from
      the gold SQL structure) and by error category from db_utils.
    - Aggregate latency (mean / p50 / p95) and cost (total, per 1k queries).
    - Write results/<run_name>/metrics.json and per-example results JSONL for error analysis.

CLI (planned):
    python -m text2sql.evaluate --pred results/<run>/predictions.jsonl --split dev
"""
