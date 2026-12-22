"""Error analysis (Phase 4): sort a run's wrong answers into types, to see what to fix next.

SQL that does not run is grouped by its SQLite error. SQL that runs but returns the wrong result
is compared with the gold SQL part by part, and gets the first difference found in this order:

    wrong_tables       a table is missing or extra (usually a JOIN)
    wrong_structure    different use of UNION / INTERSECT / EXCEPT or number of SELECTs
    wrong_output       other columns or aggregates in the outermost SELECT
    value_case         a filter value differs only in upper/lower case ('Cat' vs 'cat')
    wrong_value        same filter columns, different value
    wrong_filter       different WHERE / HAVING / join condition
    wrong_grouping     different GROUP BY
    wrong_order_limit  different ORDER BY or LIMIT
    distinct           DISTINCT added or missing
    other              none of the above

One question can be answered by many different queries, so this is the most visible difference
from the gold SQL, not proof of the cause. Reads per_example.jsonl; no GPU needed.

CLI:
    python -m text2sql.error_analysis --run sft_1.5b_colab
    python -m text2sql.error_analysis --run sft_1.5b_colab_feedback --compare sft_1.5b_colab

Writes results/<run>/error_analysis.json (counts) and error_analysis.md (counts + examples).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import sqlglot
from sqlglot import exp

from text2sql.db_utils import db_path, get_columns
from text2sql.evaluate import RESULTS_DIR, SPLITS
from text2sql.hardness import LEVELS

EXAMPLES_PER_TYPE = 3
SET_OPS = (exp.Union, exp.Intersect, exp.Except)


def _describe(sql: str, column_names: set[str]) -> dict | None:
    """The parts of a query that are compared, without aliases, case or spelling differences."""
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except sqlglot.errors.SqlglotError:
        return None
    # SQLite reads "Fiat" as a string when no column has that name; Spider's gold uses this a lot.
    for col in list(tree.find_all(exp.Column)):
        if not col.table and isinstance(col.this, exp.Identifier) and col.this.quoted \
                and col.name.lower() not in column_names:
            col.replace(exp.Literal.string(col.name))

    def text(node: exp.Expression) -> str:
        node = node.copy()
        for c in node.find_all(exp.Column):
            c.set("table", None)
        for ident in node.find_all(exp.Identifier):
            ident.set("this", ident.name.lower())
            ident.set("quoted", False)
        return node.sql(dialect="sqlite")

    def all_text(kind) -> Counter:
        return Counter(text(n) for n in tree.find_all(kind))

    conditions = [n.this for kind in (exp.Where, exp.Having) for n in tree.find_all(kind)]
    conditions += [j.args["on"] for j in tree.find_all(exp.Join) if j.args.get("on")]
    literals = [lit.name for c in conditions for lit in c.find_all(exp.Literal)]
    outer = tree
    while isinstance(outer, SET_OPS):
        outer = outer.this
    return {
        "tables": {t.name.lower() for t in tree.find_all(exp.Table)},
        "structure": (sorted(type(n).__name__ for n in tree.find_all(*SET_OPS)), len(list(tree.find_all(exp.Select)))),
        "output": Counter(text(e.unalias()) for e in getattr(outer, "expressions", [])),
        "literals": Counter(literals),
        "literals_lower": Counter(v.lower() for v in literals),
        "filter_columns": Counter(col.name.lower() for c in conditions for col in c.find_all(exp.Column)),
        "filters": Counter(text(c) for c in conditions),
        "group": all_text(exp.Group),
        "order_limit": (all_text(exp.Order), all_text(exp.Limit)),
        "distinct": len(list(tree.find_all(exp.Distinct))),
    }


def wrong_result_type(gold_sql: str, pred_sql: str, columns: dict[str, list[str]]) -> str:
    """The first visible difference between two queries that both run (see module docstring)."""
    names = {c.lower() for cols in columns.values() for c in cols}
    gold, pred = _describe(gold_sql, names), _describe(pred_sql, names)
    if gold is None or pred is None:
        return "other"
    if gold["tables"] != pred["tables"]:
        return "wrong_tables"
    if gold["structure"] != pred["structure"]:
        return "wrong_structure"
    if gold["output"] != pred["output"]:
        return "wrong_output"
    if gold["literals"] != pred["literals"]:
        if gold["literals_lower"] == pred["literals_lower"]:
            return "value_case"
        if gold["filter_columns"] == pred["filter_columns"]:
            return "wrong_value"
    if gold["filters"] != pred["filters"]:
        return "wrong_filter"
    for key, label in (("group", "wrong_grouping"), ("order_limit", "wrong_order_limit"), ("distinct", "distinct")):
        if gold[key] != pred[key]:
            return label
    return "other"


def analyze(records: list[dict], columns_of) -> tuple[dict, dict[str, list[dict]]]:
    """Counts for the report, and the failed records by type. `columns_of(db_id)` -> get_columns()."""
    by_type: dict[str, list[dict]] = {}
    for r in records:
        if not r["correct"]:
            kind = r["category"]
            if kind == "wrong_result":
                kind = wrong_result_type(r["gold_sql"], r["pred_sql"], columns_of(r["db_id"]))
            by_type.setdefault(kind, []).append(r)
    by_type = dict(sorted(by_type.items(), key=lambda kv: -len(kv[1])))
    n_db = Counter(r["db_id"] for r in records)
    wrong_db = Counter(r["db_id"] for r in records if not r["correct"])
    counts = {
        "n": len(records),
        "n_wrong": sum(wrong_db.values()),
        "types": {k: {"total": len(rs), **{lv: sum(r["hardness"] == lv for r in rs) for lv in LEVELS}}
                  for k, rs in by_type.items()},
        "databases": {db: {"wrong": w, "n": n_db[db], "accuracy": round(1 - w / n_db[db], 4)}
                      for db, w in wrong_db.most_common()},
    }
    return counts, by_type


def report(run: str, counts: dict, by_type: dict[str, list[dict]]) -> str:
    """Markdown: the counts, the weakest databases and a few examples of every type."""
    lines = [f"# Error analysis: {run}", "", f"{counts['n_wrong']} of {counts['n']:,} questions wrong. Types are "
             "explained in `src/text2sql/error_analysis.py`.", "",
             "| Type | Total | " + " | ".join(lv.capitalize() for lv in LEVELS) + " |", "|---" * (len(LEVELS) + 2) + "|"]
    lines += [f"| {k} | {c['total']} | " + " | ".join(str(c[lv]) for lv in LEVELS) + " |"
              for k, c in counts["types"].items()]
    lines += ["", "## Databases with the most errors", "", "| Database | Wrong | Questions | Accuracy |", "|---|---|---|---|"]
    lines += [f"| {db} | {d['wrong']} | {d['n']} | {d['accuracy']:.1%} |" for db, d in list(counts["databases"].items())[:8]]
    lines += ["", "## Examples"]
    for kind, rs in by_type.items():
        lines += ["", f"### {kind} ({len(rs)})"]
        step = max(len(rs) // EXAMPLES_PER_TYPE, 1)  # spread out: neighbours are often the same question reworded
        for r in rs[::step][:EXAMPLES_PER_TYPE]:
            lines += ["", f"**{r['id']}** ({r['db_id']}, {r['hardness']}): {r['question']}", "", "```sql",
                      f"-- gold\n{' '.join(r['gold_sql'].split())}", f"-- predicted\n{' '.join(r['pred_sql'].split())}", "```"]
            if r["error"]:
                lines += ["", f"`{r['error']}`"]
    return "\n".join(lines) + "\n"


def load_records(run: str) -> list[dict]:
    path = RESULTS_DIR / run / "per_example.jsonl"
    if not path.is_file():
        sys.exit(f"{path} not found. Score the run first (python -m text2sql.evaluate --pred ...).")
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="scored run in results/")
    p.add_argument("--compare", help="another scored run: show its counts next to this one")
    p.add_argument("--split", choices=sorted(SPLITS), default="dev")
    args = p.parse_args()

    cache: dict[str, dict] = {}

    def columns_of(db_id: str) -> dict[str, list[str]]:
        if db_id not in cache:
            cache[db_id] = get_columns(db_path(db_id, test=SPLITS[args.split][1]))
        return cache[db_id]

    counts, by_type = analyze(load_records(args.run), columns_of)
    out_dir: Path = RESULTS_DIR / args.run
    (out_dir / "error_analysis.json").write_text(json.dumps({"run_name": args.run, **counts}, indent=2) + "\n")
    (out_dir / "error_analysis.md").write_text(report(args.run, counts, by_type))
    other = analyze(load_records(args.compare), columns_of)[0] if args.compare else None

    print(f"\n{args.run}: {counts['n_wrong']} of {counts['n']:,} wrong")
    print(f"\n  {'type':18s}" + "".join(f"{lv:>8}" for lv in LEVELS) + f"{'total':>8}"
          + (f"   {args.compare}" if other else ""))
    types = list(counts["types"]) + [k for k in (other or {"types": ()})["types"] if k not in counts["types"]]
    for k in types:
        c = counts["types"].get(k, dict.fromkeys(("total", *LEVELS), 0))
        print(f"  {k:18s}" + "".join(f"{c[lv]:8d}" for lv in LEVELS) + f"{c['total']:8d}"
              + (f"   {other['types'].get(k, {'total': 0})['total']}" if other else ""))
    print("\n  most errors: " + ", ".join(f"{db} {d['wrong']}/{d['n']}" for db, d in list(counts["databases"].items())[:5]))
    print(f"\nWrote results/{args.run}/error_analysis.json and error_analysis.md")


if __name__ == "__main__":
    main()
