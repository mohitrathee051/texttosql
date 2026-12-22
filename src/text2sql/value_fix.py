"""Value fix (Phase 4): spell filter values the way the database does.

String comparison in SQLite is case-sensitive, and the model only sees the schema, not the data.
So for "How many dogs...?" it may write PetType = 'Dog' when the database stores 'dog', and the
query silently finds nothing. This step looks the value up and corrects its upper/lower case:

    for every  column = 'value',  column != 'value'  and  column IN ('value', ...)
    - the value is in that column exactly as written    -> leave it
    - it is there in exactly one other-case spelling    -> use that spelling
    - it is not there, or in several spellings          -> leave it

Only the quoted value changes; the rest of the SQL stays as the model wrote it. No model and no
gold SQL are involved, just read-only lookups in the database the query is about to run on, so it
works on any run, including the API baseline. Compare models with the same steps applied to both.

CLI (CPU, seconds):
    python -m text2sql.value_fix --from-run sft_1.5b_colab_resample
    python -m text2sql.value_fix --from-run groq_gpt-oss-120b
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import sqlglot
from sqlglot import exp
from tqdm import tqdm

from text2sql.db_utils import db_path, execute, get_columns
from text2sql.evaluate import RESULTS_DIR, SPLITS, compute_metrics, evaluate, load_predictions, load_split, \
    print_summary, write_outputs
from text2sql.self_correct import tables_by_alias

# Whole quoted pieces; a doubled quote inside is an escaped one ('O''Neil').
_QUOTED = re.compile(r"""'(?:[^']|'')*'|"(?:[^"]|"")*"|`[^`]*`""")


def _comparisons(sql: str, column_names: set[str]) -> list[tuple[exp.Column, str]]:
    """(column, string value) for every =, != and IN filter."""
    def value_of(node) -> str | None:
        if isinstance(node, exp.Literal) and node.is_string:
            return node.name
        # SQLite reads "Dog" as a string when no column has that name.
        if isinstance(node, exp.Column) and not node.table and isinstance(node.this, exp.Identifier) \
                and node.this.quoted and node.name.lower() not in column_names:
            return node.name
        return None

    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except sqlglot.errors.SqlglotError:
        return []
    found = []
    for node in tree.find_all(exp.EQ, exp.NEQ, exp.In):
        values = node.expressions if isinstance(node, exp.In) else [node.expression]
        if isinstance(node.this, exp.Column):
            found += [(node.this, v) for v in map(value_of, values) if v is not None]
    return found


def _spellings(db_file: Path, table: str, column: str, value: str) -> set[str]:
    """How the database spells this value in this column, ignoring upper/lower case."""
    t, c, v = table.replace('"', '""'), column.replace('"', '""'), value.replace("'", "''")
    result = execute(db_file, f"SELECT DISTINCT \"{c}\" FROM \"{t}\" WHERE \"{c}\" = '{v}' COLLATE NOCASE")
    return {row[0] for row in result.rows or [] if isinstance(row[0], str)}


def fix_value_case(sql: str, db_file: Path, columns: dict[str, list[str]]) -> tuple[str, dict[str, str]]:
    """Returns (SQL, {old value: new value}); the SQL is unchanged if there is nothing to fix."""
    aliases = tables_by_alias(sql)
    used = set().union(*aliases.values()) if aliases else set()
    fixes: dict[str, str] = {}
    keep: set[str] = set()  # values that some filter needs exactly as they are
    for col, value in _comparisons(sql, {c.lower() for cols in columns.values() for c in cols}):
        tables = aliases.get(col.table.lower(), set()) if col.table else used
        spelled = set().union(*(_spellings(db_file, t, c, value) for t, cols in columns.items() if t.lower() in tables
                                for c in cols if c.lower() == col.name.lower()))
        if len(spelled) == 1 and value not in spelled and fixes.get(value, min(spelled)) in spelled:
            fixes[value] = min(spelled)
        else:
            keep.add(value)
    fixes = {old: new for old, new in fixes.items() if old not in keep}
    if not fixes:
        return sql, {}

    def replace(m: re.Match) -> str:
        quote = m[0][0]
        value = m[0][1:-1].replace(quote * 2, quote)
        if quote == "`" or value not in fixes:
            return m[0]
        return "'" + fixes[value].replace("'", "''") + "'"

    return _QUOTED.sub(replace, sql), fixes


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--from-run", required=True, help="finished run in results/ to post-process")
    p.add_argument("--run-name", help="results/<run-name>/ (default: <from-run>_values)")
    args = p.parse_args()

    src_dir, run_name = RESULTS_DIR / args.from_run, args.run_name or f"{args.from_run}_values"
    if not (src_dir / "predictions.jsonl").is_file() or not (src_dir / "run_config.json").is_file():
        sys.exit(f"No finished run in {src_dir} (needs predictions.jsonl and run_config.json).")
    if run_name == args.from_run:
        sys.exit("--run-name must differ from --from-run: the original run is kept as it is.")
    config = json.loads((src_dir / "run_config.json").read_text())
    split = config["split"]
    examples, test_db = load_split(split), SPLITS[split][1]
    source = load_predictions(src_dir / "predictions.jsonl", examples)

    preds, changed, seconds = {}, [], 0.0
    schema: dict[str, dict] = {}
    for i in tqdm(sorted(source), desc="fixing values", unit="q"):
        db_id = examples[i]["db_id"]
        db_file = db_path(db_id, test=test_db)
        if db_id not in schema:
            schema[db_id] = get_columns(db_file)
        start = time.perf_counter()
        sql, fixes = fix_value_case(source[i]["pred_sql"], db_file, schema[db_id])
        elapsed = time.perf_counter() - start
        seconds += elapsed
        preds[i] = {**source[i], "pred_sql": sql}
        if "latency_s" in source[i]:
            preds[i]["latency_s"] = round(source[i]["latency_s"] + elapsed, 4)
        if fixes:
            preds[i]["value_fixes"] = fixes
            changed.append(i)

    out_dir = RESULTS_DIR / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "predictions.jsonl", "w") as f:
        for i in sorted(preds):
            f.write(json.dumps(preds[i], ensure_ascii=False) + "\n")

    before = {r["id"]: r["correct"] for r in evaluate(examples, {i: source[i] for i in changed}, split=split,
                                                      show_progress=False)}
    records = evaluate(examples, preds, split=split)
    after = {r["id"]: r["correct"] for r in records if r["id"] in before}
    summary = {"source_run": args.from_run, "changed": len(changed),
               "fixed": sum(after[i] and not before[i] for i in changed),
               "broken": sum(before[i] and not after[i] for i in changed),
               "ms_per_question": round(1000 * seconds / max(len(preds), 1), 1)}
    config["value_fix"] = summary
    (out_dir / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")
    metrics = compute_metrics(records, run_name=run_name, split=split, n_split=len(examples), settings=config)
    write_outputs(records, metrics, out_dir)
    print_summary(metrics, out_dir)
    n_before = metrics["n_correct"] - summary["fixed"] + summary["broken"]
    print(f"\nValue fix: {summary['changed']} queries changed, {summary['fixed']} fixed, {summary['broken']} broken, "
          f"{summary['ms_per_question']} ms per question")
    print(f"Accuracy {n_before / len(records):.1%} -> {metrics['execution_accuracy']:.1%}")


if __name__ == "__main__":
    main()
