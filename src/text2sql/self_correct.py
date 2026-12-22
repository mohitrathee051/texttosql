"""Self-correction (Phase 4): give the model a second chance when its SQL does not run.

Takes a finished local run (results/<run>/predictions.jsonl), executes every predicted SQL,
and retries only the ones SQLite refuses to run. Everything else is copied unchanged.

    1. Run the predicted SQL. If it executes, keep it, even if the result might be wrong:
       in real use nobody has the gold answer, so an error is the only signal we may use.
    2. If it fails, ask the same model again (at most --max-rounds times) and stop at the first
       SQL that runs. The gold SQL is never read before the final scoring.

Two methods, so we can tell whether the error message itself is what helps:
    feedback   show the model its failed SQL, SQLite's error and a hint looked up in the schema
               ("T2 is the table ..., the column name is in the table singer"). The first retry is
               greedy; later ones sample, because greedy tends to repeat the same mistake.
    resample   the control: ask the original question again with sampling, no error message.

An SQL that fails is always scored as wrong, so retrying it can never lower the accuracy.
Queries that run but return no rows are not retried: on Spider dev that is as often correct as
not (44 correct vs 46 wrong for the fine-tuned 1.5B).

latency_s and the token counts of a retried question include all of its attempts.

CLI (re-running the same command resumes; --limit is a quick look, the full run continues from it):
    python -m text2sql.self_correct --from-run sft_1.5b_colab --limit 5
    python -m text2sql.self_correct --from-run sft_1.5b_colab
    python -m text2sql.self_correct --from-run sft_1.5b_colab --method resample
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import sqlglot
from sqlglot import exp
from tqdm import tqdm

from text2sql.db_utils import db_path, execute, get_columns, get_schema_ddl
from text2sql.evaluate import RESULTS_DIR, SPLITS, compute_metrics, evaluate, load_predictions, load_split, \
    print_summary, write_outputs
from text2sql.prompts import CORRECTION_VERSION, build_correction_messages, build_messages, extract_sql

METHODS = ("feedback", "resample")
DEFAULT_MAX_ROUNDS = 3
DEFAULT_TEMPERATURE = 0.7


# ---------------------------------------------------------------- hints from the schema

def _tables_by_alias(sql: str) -> dict[str, set[str]]:
    """Lower-case alias (and table name) -> tables it stands for. Subqueries may reuse an alias."""
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except sqlglot.errors.SqlglotError:
        return {}
    tables: dict[str, set[str]] = {}
    for t in tree.find_all(exp.Table):
        tables.setdefault((t.alias or t.name).lower(), set()).add(t.name.lower())
    return tables


def _simplify(name: str) -> str:
    return re.sub(r"[\W_]+", "", name.lower())


def _column_hint(name: str, sql: str, columns: dict[str, list[str]]) -> str:
    qualifier, _, column = name.rpartition(".")
    aliases = _tables_by_alias(sql)
    used = set().union(*aliases.values()) if aliases else set()
    owners = [t for t, cols in columns.items() if column.lower() in (c.lower() for c in cols)]
    owner_used = any(t.lower() in used for t in owners)
    parts = []

    if qualifier:
        if aliases and qualifier.lower() not in aliases:
            parts.append(f"{qualifier} is not defined in the FROM clause.")
        suspects = aliases.get(qualifier.lower(), set())
    else:
        # The owner is in the query, so the column was used in a subquery that reads another table.
        suspects = used if owner_used else set()
    for table, cols in columns.items():
        if table.lower() in suspects and table not in owners:
            alias = qualifier and qualifier.lower() != table.lower()
            parts.append(f"{f'{qualifier} is the table {table}, which' if alias else f'The table {table}'} "
                         f"only has the columns {', '.join(cols)}.")

    if owners:
        shown = []
        for t in owners:
            other_names = [a for a, tables in aliases.items() if t.lower() in tables and a != t.lower()]
            shown.append(f"{t} ({', '.join(other_names).upper()})" if other_names else t)
        parts.append(f"The column {column} is in the table{'s' if len(owners) > 1 else ''} {', '.join(shown)}.")
        if aliases and not owner_used:
            parts.append("The query has to join it." if len(owners) == 1 else "The query has to join one of them.")
    else:
        spelled: dict[str, list[str]] = {}
        for table, cols in columns.items():
            for c in cols:
                spelled.setdefault(_simplify(c), []).append(f"{table}.{c}")
        close = difflib.get_close_matches(_simplify(column), list(spelled), n=3, cutoff=0.6)
        parts.append(f"No table has a column named {column}.")
        if close:
            parts.append(f"Similar columns: {', '.join(full for key in close for full in spelled[key])}.")
    return " ".join(parts)


def error_hint(sql: str, error: str, columns: dict[str, list[str]]) -> str:
    """What the schema says about a SQLite error, in one or two sentences ("" if nothing useful)."""
    # Newer SQLite versions append ' - should this be a string literal in single-quotes?'
    m = re.match(r"no such column: (.+?)(?: - should this be .*)?$", error)
    if m:
        return _column_hint(re.sub(r'["`\[\]]', "", m[1]), sql, columns)
    if error.startswith("no such table"):
        return f"The tables in this database are {', '.join(columns)}."
    m = re.match(r"ambiguous column name: (.+)$", error)
    if m:
        return f"More than one joined table has the column {m[1]}. Put a table alias in front of it, like T1.{m[1]}."
    if error.startswith("misuse of aggregate"):
        return "Aggregates such as count(*) are not allowed in WHERE. Use GROUP BY with HAVING."
    return ""


# ---------------------------------------------------------------- the retry loop

def correct_one(generate: Callable[[list[dict], float, int], dict], *, schema: str, question: str,
                columns: dict[str, list[str]], db_file: Path, failed_sql: str, error: str,
                method: str = "feedback", max_rounds: int = DEFAULT_MAX_ROUNDS,
                temperature: float = DEFAULT_TEMPERATURE, seed: int = 0) -> tuple[str, list[dict]]:
    """Retry one failed SQL. Returns (SQL to use, attempts); the original SQL if no retry ran.

    `generate(messages, temperature, seed)` returns a dict like infer.generate_one.
    """
    sql, attempts = failed_sql, []
    for round_no in range(1, max_rounds + 1):
        if method == "feedback":
            hint = error_hint(sql, error, columns)
            messages = build_correction_messages(schema, question, sql, error, hint)
            t = 0.0 if round_no == 1 else temperature
        else:
            hint, messages, t = "", build_messages(schema, question), temperature
        gen = generate(messages, t, seed + round_no)
        new_sql = extract_sql(gen["raw_output"])
        result = execute(db_file, new_sql)
        attempts.append({"round": round_no, "temperature": t, "hint": hint, "pred_sql": new_sql,
                         "error": result.error, **gen})
        if result.ok:
            return new_sql, attempts
        if new_sql:  # the next round gets feedback on the newest attempt
            sql, error = new_sql, result.error
    return failed_sql, attempts


def merge(original: dict, sql: str, attempts: list[dict]) -> dict:
    """The original prediction updated with the corrected SQL and the total cost of all attempts."""
    record = {**original, "pred_sql": sql, "attempts": attempts}
    if attempts and attempts[-1]["error"] is None:
        record["raw_output"] = attempts[-1]["raw_output"]
    for key in ("latency_s", "input_tokens", "output_tokens"):
        if key in original:
            record[key] = round(original[key] + sum(a[key] for a in attempts), 4)
    return record


def summarize(records: list[dict], retried: dict[int, dict]) -> dict:
    """What happened to the retried questions. The others are unchanged, so before = after - fixed."""
    verdicts = {r["id"]: r for r in records if r["id"] in retried}
    fixed = [i for i, r in verdicts.items() if r["correct"]]
    n_correct = sum(r["correct"] for r in records)
    return {
        "failed_before": len(retried),
        "now_correct": len(fixed),
        "now_runs_but_wrong": sum(r["category"] == "wrong_result" for r in verdicts.values()),
        "still_failing": sum(not r["correct"] and r["category"] != "wrong_result" for r in verdicts.values()),
        "n_correct_before": n_correct - len(fixed),
        "accuracy_before": round((n_correct - len(fixed)) / len(records), 4),
        "correct_by_round": dict(sorted(Counter(len(retried[i]["attempts"]) for i in fixed).items())),
        "retry_seconds_mean": round(sum(a["latency_s"] for p in retried.values() for a in p["attempts"])
                                    / max(len(retried), 1), 2),
    }


# ---------------------------------------------------------------- CLI

def _show(question: str, first_sql: str, first_error: str, attempts: list[dict]) -> None:
    tqdm.write(f"\nQ: {question}\n   failed: {first_sql}\n           {first_error}")
    for a in attempts:
        if a["hint"]:
            tqdm.write(f"   hint:   {a['hint']}")
        tqdm.write(f"   try {a['round']}:  {a['pred_sql']}\n           {a['error'] or 'runs'}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--from-run", required=True, help="finished local run in results/ to correct")
    p.add_argument("--method", choices=METHODS, default="feedback")
    p.add_argument("--max-rounds", type=int, default=DEFAULT_MAX_ROUNDS, help="retries per question (default: %(default)s)")
    p.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE,
                   help="for the sampled retries (default: %(default)s)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-name", help="results/<run-name>/ (default: <from-run>_<method>)")
    p.add_argument("--limit", type=int, help="retry only the first N failed questions and print them; no scoring")
    p.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    p.add_argument("--overwrite", action="store_true", help="discard earlier retries of this run")
    args = p.parse_args()
    if args.max_rounds < 1 or args.temperature <= 0:
        p.error("--max-rounds must be at least 1 and --temperature above 0")

    src_dir = RESULTS_DIR / args.from_run
    if not (src_dir / "predictions.jsonl").is_file() or not (src_dir / "run_config.json").is_file():
        sys.exit(f"No finished run in {src_dir} (needs predictions.jsonl and run_config.json).")
    src_config = json.loads((src_dir / "run_config.json").read_text())
    if "max_seq_length" not in src_config:
        sys.exit(f"{args.from_run} was not made by text2sql.infer. Only local runs can be corrected.")
    split = src_config["split"]
    examples, test_db = load_split(split), SPLITS[split][1]
    source = load_predictions(src_dir / "predictions.jsonl", examples)

    run_name = args.run_name or f"{args.from_run}_{args.method}"
    out_dir = args.out_dir / run_name
    if out_dir.resolve() == src_dir.resolve():
        sys.exit("--run-name must differ from --from-run: the original run is kept as it is.")
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path, config_path = out_dir / "predictions.jsonl", out_dir / "run_config.json"

    settings = {"source_run": args.from_run, "method": args.method, "max_rounds": args.max_rounds,
                "temperature": args.temperature, "seed": args.seed, "correction_version": CORRECTION_VERSION}
    config = {**{k: src_config.get(k) for k in ("model", "adapter", "split", "prompt_version", "max_new_tokens",
                                                "max_seq_length", "load_in_4bit", "dtype", "batch_size")},
              "self_correction": settings}

    done: dict[int, dict] = {}
    if pred_path.exists() and not args.overwrite:
        old = json.loads(config_path.read_text()) if config_path.exists() else {}
        if any(old.get(k) != config[k] for k in ("model", "adapter", "split", "self_correction")):
            sys.exit(f"{pred_path} exists from a different setup. Use another --run-name, or --overwrite.")
        done, config = load_predictions(pred_path, examples), {**old, **config}
    elif pred_path.exists():
        pred_path.unlink()
    config_path.write_text(json.dumps(config, indent=2) + "\n")

    failed: dict[int, str] = {}  # id -> SQLite's error
    for i in tqdm(sorted(source), desc="running the original SQL", unit="q"):
        result = execute(db_path(examples[i]["db_id"], test=test_db), source[i]["pred_sql"])
        if not result.ok:
            failed[i] = result.error
    with open(pred_path, "a") as f:
        for i in sorted(source):
            if i not in failed and i not in done:
                f.write(json.dumps(source[i], ensure_ascii=False) + "\n")

    todo = [i for i in failed if i not in done]
    print(f"{len(source)} predictions, {len(failed)} do not run: {len(failed) - len(todo)} already retried, "
          f"{len(todo)} to go -> {pred_path}")
    if args.limit:
        todo = todo[: args.limit]

    if todo:
        import torch

        from text2sql.infer import generate_one, load_model

        model, tokenizer = load_model(config["model"], config["adapter"], config["max_seq_length"])
        torch.cuda.reset_peak_memory_stats()

        def generate(messages: list[dict], temperature: float, seed: int) -> dict:
            return generate_one(model, tokenizer, messages, config["max_new_tokens"], temperature, seed)

        with open(pred_path, "a") as f:
            for i in tqdm(todo, desc=args.method, unit="q"):
                ex = examples[i]
                db_file = db_path(ex["db_id"], test=test_db)
                sql, attempts = correct_one(
                    generate, schema=get_schema_ddl(db_file), question=ex["question"],
                    columns=get_columns(db_file), db_file=db_file, failed_sql=source[i]["pred_sql"],
                    error=failed[i], method=args.method, max_rounds=args.max_rounds,
                    temperature=args.temperature, seed=args.seed + 1000 * i)  # own seed: resuming changes nothing
                f.write(json.dumps(merge(source[i], sql, attempts), ensure_ascii=False) + "\n")
                f.flush()
                if args.limit:
                    _show(ex["question"], source[i]["pred_sql"], failed[i], attempts)
        config.update({"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
                       "peak_vram_allocated_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
                       "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        config_path.write_text(json.dumps(config, indent=2) + "\n")

    preds = load_predictions(pred_path, examples)
    left = [i for i in failed if i not in preds]
    if left:
        print(f"\n{len(left)} failed questions left. Run the same command without --limit to finish and score.")
        return

    records = evaluate(examples, preds, split=split)
    metrics = compute_metrics(records, run_name=run_name, split=split, n_split=len(examples), settings=config)
    s = metrics["self_correction"] = summarize(records, {i: preds[i] for i in failed})
    write_outputs(records, metrics, out_dir)
    print_summary(metrics, out_dir)
    print(f"\nSelf-correction ({args.method}): {s['failed_before']} SQL errors -> {s['now_correct']} correct, "
          f"{s['now_runs_but_wrong']} run but wrong, {s['still_failing']} still fail")
    print(f"Accuracy {s['accuracy_before']:.1%} -> {metrics['execution_accuracy']:.1%}   "
          f"correct by round: {s['correct_by_round']}   extra time per retried question: {s['retry_seconds_mean']} s")


if __name__ == "__main__":
    main()
