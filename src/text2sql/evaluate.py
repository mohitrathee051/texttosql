"""Execution-based evaluation harness for Text-to-SQL (Phase 1): "the checker".

For every example, run the gold SQL and the predicted SQL on the example's SQLite
database (read-only, with a timeout, via db_utils) and count the prediction correct if
both return the same result. Then aggregate: accuracy overall and by Spider hardness,
error categories, latency and cost.

Predictions file (JSONL, one object per line):
    required: "id"        index of the example in the split file (0-based)
              "pred_sql"  the SQL to check (already extracted from the model output)
    optional: "db_id", "question"   if present, checked against the split (catches misaligned files)
              "raw_output", "latency_s", "input_tokens", "output_tokens", "cost_usd"
Only ids present in the file are evaluated, so quick runs on a subset work; metrics
report how many examples were evaluated out of the split.

Result comparison (same rules as the Spider test-suite evaluation):
    - Row order matters only if the gold SQL has ORDER BY; otherwise rows are compared
      as a multiset (duplicates count).
    - Columns may come back in a different order (SELECT a, b vs SELECT b, a).
    - Floats are compared after rounding to 6 decimals (66.66666666666667 vs ...671).
    - Missing or extra rows/columns make the prediction wrong. Strings are case-sensitive.

Outputs in results/<run_name>/:
    metrics.json        summary (what goes into the README table)
    per_example.jsonl   one line per example: gold, prediction, verdict, error category

CLI:
    python -m text2sql.evaluate --pred results/<run>/predictions.jsonl
    python -m text2sql.evaluate --self-check      # gold SQL vs itself: must score 100%
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from tqdm import tqdm

from text2sql.db_utils import DEFAULT_MAX_ROWS, DEFAULT_TIMEOUT_S, ROOT, SPIDER_DIR, db_path, execute
from text2sql.hardness import LEVELS, hardness

RESULTS_DIR = ROOT / "results"
SPLITS = {  # split name -> (file, uses test_database/)
    "dev": ("dev.json", False),
    "test": ("test.json", True),
    "train_spider": ("train_spider.json", False),
    "train_others": ("train_others.json", False),
}
FLOAT_DECIMALS = 6
MAX_COLUMN_MAPPINGS = 10_000  # cap on column-order permutations tried per example
OPTIONAL_PASSTHROUGH = ("raw_output", "latency_s", "input_tokens", "output_tokens", "cost_usd")


# ---------------------------------------------------------------- result comparison

def _norm_value(v):
    if isinstance(v, float) and math.isfinite(v):
        return round(v, FLOAT_DECIMALS) + 0.0  # + 0.0 turns -0.0 into 0.0
    return v


def _norm_rows(rows: list[tuple]) -> list[tuple]:
    return [tuple(_norm_value(v) for v in row) for row in rows]


def _column_mappings(candidates: list[list[int]], limit: int):
    """Yield injective mappings gold column i -> pred column j, with j taken from candidates[i]."""
    n, used, mapping, produced = len(candidates), set(), [0] * len(candidates), 0

    def backtrack(i: int):
        nonlocal produced
        if produced >= limit:
            return
        if i == n:
            produced += 1
            yield tuple(mapping)
            return
        for j in candidates[i]:
            if j not in used:
                used.add(j)
                mapping[i] = j
                yield from backtrack(i + 1)
                used.discard(j)

    yield from backtrack(0)


def results_match(gold_rows: list[tuple], pred_rows: list[tuple], order_matters: bool) -> bool:
    """True if the predicted result equals the gold result (see module docstring for the rules)."""
    gold, pred = _norm_rows(gold_rows), _norm_rows(pred_rows)
    if len(gold) != len(pred):
        return False
    if not gold:
        return True  # both empty
    n_cols = len(gold[0])
    if len(pred[0]) != n_cols:
        return False

    # A predicted column can only stand in for a gold column if it holds the same values.
    gold_cols = [Counter(c) for c in zip(*gold)]
    pred_cols = [Counter(c) for c in zip(*pred)]
    candidates = [[j for j in range(n_cols) if pred_cols[j] == g] for g in gold_cols]
    if any(not c for c in candidates):
        return False

    gold_multiset = None if order_matters else Counter(gold)
    for mapping in _column_mappings(candidates, MAX_COLUMN_MAPPINGS):
        permuted = [tuple(row[j] for j in mapping) for row in pred]
        if order_matters:
            if permuted == gold:
                return True
        elif Counter(permuted) == gold_multiset:
            return True
    return False


def has_order_by(sql: str) -> bool:
    return re.search(r"\border\s+by\b", sql, flags=re.IGNORECASE) is not None


# ---------------------------------------------------------------- loading

def load_split(split: str, spider_dir: Path = SPIDER_DIR) -> list[dict]:
    fname, _ = SPLITS[split]
    path = Path(spider_dir) / fname
    if not path.is_file():
        sys.exit(f"{path} not found. Run: python scripts/download_data.py")
    return json.loads(path.read_text())


def load_predictions(path: Path, examples: list[dict]) -> dict[int, dict]:
    """Read a predictions JSONL and check it lines up with the split."""
    preds: dict[int, dict] = {}
    with open(path) as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            p = json.loads(line)
            i = p.get("id")
            if not isinstance(i, int) or not 0 <= i < len(examples):
                raise ValueError(f"{path}:{line_no}: id {i!r} is not a valid index into the split")
            if i in preds:
                raise ValueError(f"{path}:{line_no}: duplicate id {i}")
            for key in ("db_id", "question"):
                if key in p and p[key] != examples[i][key]:
                    raise ValueError(f"{path}:{line_no}: {key} does not match example {i} of the split "
                                     f"(is this the right --split?)")
            preds[i] = p
    return preds


# ---------------------------------------------------------------- evaluation

def evaluate_example(gold_sql: str, pred_sql: str, db_file: Path,
                     timeout_s: float = DEFAULT_TIMEOUT_S, max_rows: int = DEFAULT_MAX_ROWS) -> dict:
    """Execute gold and predicted SQL and compare. Returns correct / category / error."""
    gold = execute(db_file, gold_sql, timeout_s, max_rows)
    if not gold.ok:
        return {"correct": False, "category": "gold_error", "error": f"gold failed: {gold.error}"}
    pred = execute(db_file, pred_sql, timeout_s, max_rows)
    if not pred.ok:
        return {"correct": False, "category": pred.category, "error": pred.error}
    if results_match(gold.rows, pred.rows, has_order_by(gold_sql)):
        return {"correct": True, "category": "correct", "error": None}
    return {"correct": False, "category": "wrong_result", "error": None}


def evaluate(examples: list[dict], preds: dict[int, dict], *, split: str = "dev",
             spider_dir: Path = SPIDER_DIR, timeout_s: float = DEFAULT_TIMEOUT_S,
             max_rows: int = DEFAULT_MAX_ROWS, show_progress: bool = True) -> list[dict]:
    """Evaluate every example that has a prediction. Returns one record per example."""
    test_db = SPLITS[split][1]
    records = []
    for i in tqdm(sorted(preds), desc="checking", unit="q", disable=not show_progress):
        ex, p = examples[i], preds[i]
        verdict = evaluate_example(ex["query"], p.get("pred_sql") or "",
                                   db_path(ex["db_id"], spider_dir, test_db), timeout_s, max_rows)
        record = {"id": i, "db_id": ex["db_id"], "question": ex["question"],
                  "hardness": hardness(ex["query"]), "gold_sql": ex["query"],
                  "pred_sql": p.get("pred_sql") or "", **verdict}
        record.update({k: p[k] for k in OPTIONAL_PASSTHROUGH if k in p})
        records.append(record)
    return records


def compute_metrics(records: list[dict], *, run_name: str, split: str, n_split: int,
                    settings: dict | None = None) -> dict:
    n = len(records)
    n_correct = sum(r["correct"] for r in records)

    by_hardness = {}
    for level in (*LEVELS, "unknown"):
        rs = [r for r in records if r["hardness"] == level]
        if rs or level != "unknown":
            c = sum(r["correct"] for r in rs)
            by_hardness[level] = {"n": len(rs), "correct": c, "accuracy": round(c / len(rs), 4) if rs else None}

    metrics = {
        "run_name": run_name,
        "split": split,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_evaluated": n,
        "n_in_split": n_split,
        "execution_accuracy": round(n_correct / n, 4) if n else None,
        "n_correct": n_correct,
        "by_hardness": by_hardness,
        "categories": dict(Counter(r["category"] for r in records).most_common()),
    }

    latencies = [r["latency_s"] for r in records if isinstance(r.get("latency_s"), (int, float))]
    if latencies:
        lat = np.asarray(latencies, dtype=float)
        metrics["latency_s"] = {"mean": round(float(lat.mean()), 4), "p50": round(float(np.percentile(lat, 50)), 4),
                                "p95": round(float(np.percentile(lat, 95)), 4), "n": len(latencies)}
    for key in ("input_tokens", "output_tokens"):
        vals = [r[key] for r in records if isinstance(r.get(key), (int, float))]
        if vals:
            metrics.setdefault("tokens", {})[key] = int(sum(vals))
    costs = [r["cost_usd"] for r in records if isinstance(r.get("cost_usd"), (int, float))]
    if costs:
        metrics["cost_usd"] = {"total": round(sum(costs), 6),
                               "per_1k_queries": round(sum(costs) / len(costs) * 1000, 6)}
    if settings:
        metrics["settings"] = settings
    return metrics


def write_outputs(records: list[dict], metrics: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    with open(out_dir / "per_example.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def print_summary(metrics: dict, out_dir: Path) -> None:
    n, total = metrics["n_evaluated"], metrics["n_in_split"]
    acc = metrics["execution_accuracy"]
    print(f"\nRun: {metrics['run_name']}   split: {metrics['split']}   evaluated: {n:,} / {total:,}")
    print(f"Execution accuracy: {metrics['n_correct']:,} / {n:,} = {acc:.1%}" if n else "Nothing evaluated.")
    print("\n  hardness      n   correct  accuracy")
    for level, h in metrics["by_hardness"].items():
        a = f"{h['accuracy']:.1%}" if h["accuracy"] is not None else "-"
        print(f"  {level:8s} {h['n']:6,} {h['correct']:9,} {a:>9}")
    print("\n  outcome                count")
    for cat, c in metrics["categories"].items():
        print(f"  {cat:20s} {c:7,}")
    if "latency_s" in metrics:
        lat = metrics["latency_s"]
        print(f"\nLatency: mean {lat['mean']:.3f}s  p50 {lat['p50']:.3f}s  p95 {lat['p95']:.3f}s")
    if "cost_usd" in metrics:
        print(f"Cost: ${metrics['cost_usd']['total']:.4f} total, ${metrics['cost_usd']['per_1k_queries']:.4f} per 1k queries")
    print(f"\nWrote {out_dir.relative_to(ROOT) if out_dir.is_relative_to(ROOT) else out_dir}/metrics.json and per_example.jsonl")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--pred", type=Path, help="predictions JSONL to score")
    src.add_argument("--self-check", action="store_true", help="score the gold SQL against itself (should be 100%%)")
    p.add_argument("--split", choices=sorted(SPLITS), default="dev")
    p.add_argument("--run-name", help="results/<run-name>/ (default: the predictions file's folder name)")
    p.add_argument("--limit", type=int, help="only evaluate the first N examples")
    p.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S, help="seconds per query (default: %(default)s)")
    p.add_argument("--max-rows", type=int, default=DEFAULT_MAX_ROWS, help="row cap per query (default: %(default)s)")
    p.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = p.parse_args()

    examples = load_split(args.split)
    if args.self_check:
        preds = {i: {"id": i, "pred_sql": ex["query"]} for i, ex in enumerate(examples)}
        run_name = args.run_name or f"gold_self_check_{args.split}"
    else:
        preds = load_predictions(args.pred, examples)
        run_name = args.run_name or args.pred.resolve().parent.name
    if args.limit:
        preds = {i: preds[i] for i in sorted(preds)[: args.limit]}

    records = evaluate(examples, preds, split=args.split, timeout_s=args.timeout, max_rows=args.max_rows)
    metrics = compute_metrics(records, run_name=run_name, split=args.split, n_split=len(examples),
                              settings={"timeout_s": args.timeout, "max_rows": args.max_rows,
                                        "float_decimals": FLOAT_DECIMALS})
    out_dir = args.out_dir / run_name
    write_outputs(records, metrics, out_dir)
    print_summary(metrics, out_dir)


if __name__ == "__main__":
    main()
