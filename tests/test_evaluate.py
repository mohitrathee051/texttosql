"""evaluate: result comparison rules, verdicts, metrics, and the predictions file format."""

import json
import sqlite3

import pytest

from text2sql.evaluate import (
    compute_metrics,
    evaluate,
    evaluate_example,
    has_order_by,
    load_predictions,
    results_match,
)

# ---------------------------------------------------------------- results_match


@pytest.mark.parametrize("gold, pred, order_matters, expected", [
    # same rows, different order: fine unless the gold query has ORDER BY
    ([(1,), (2,)], [(2,), (1,)], False, True),
    ([(1,), (2,)], [(2,), (1,)], True, False),
    ([(1,), (2,)], [(1,), (2,)], True, True),
    # columns in a different order
    ([("Asha", 30), ("Ben", 25)], [(30, "Asha"), (25, "Ben")], False, True),
    ([("Asha", 30), ("Ben", 25)], [(25, "Ben"), (30, "Asha")], False, True),
    # duplicates count (multiset, not set)
    ([(1,), (2,), (2,)], [(1,), (1,), (2,)], False, False),
    ([(1,), (1,)], [(1,)], False, False),
    # float rounding noise and int/float of the same value
    ([(0.3,)], [(0.1 + 0.2,)], False, True),          # 0.30000000000000004
    ([(66.66666666666667,)], [(66.66666666666666,)], False, True),
    ([(6,)], [(6.0,)], False, True),
    ([(0.5,)], [(0.6,)], False, False),
    # extra / missing columns or rows
    ([("Asha",)], [("Asha", 30)], False, False),
    ([("Asha", 30)], [("Asha",)], False, False),
    ([], [], False, True),
    ([], [(1,)], False, False),
    # strings are case-sensitive; NULL is a value
    ([("Pune",)], [("pune",)], False, False),
    ([(None,)], [(None,)], False, True),
    # same column values but rows paired differently -> wrong
    ([("a", 1), ("b", 2)], [("a", 2), ("b", 1)], False, False),
])
def test_results_match(gold, pred, order_matters, expected):
    assert results_match(gold, pred, order_matters) is expected


def test_identical_columns_are_handled():
    # two columns with the same values: any mapping works, must not blow up
    rows = [(1, 1, "x"), (2, 2, "y")]
    assert results_match(rows, [(r[2], r[0], r[1]) for r in rows], order_matters=False)


def test_has_order_by():
    assert has_order_by("SELECT a FROM t ORDER  BY a")
    assert has_order_by("select a from t order by a desc limit 1")
    assert not has_order_by("SELECT border_by FROM t")


# ---------------------------------------------------------------- end to end on a toy "Spider"


@pytest.fixture
def toy_spider(tmp_path):
    db_dir = tmp_path / "database" / "toy"
    db_dir.mkdir(parents=True)
    con = sqlite3.connect(db_dir / "toy.sqlite")
    con.executescript("""
        CREATE TABLE singer (singer_id INTEGER PRIMARY KEY, name TEXT, country TEXT, age INTEGER);
        INSERT INTO singer VALUES (1, 'Asha', 'India', 30), (2, 'Ben', 'UK', 25), (3, 'Chen', 'China', 41);
    """)
    con.commit()
    con.close()
    examples = [
        {"db_id": "toy", "question": "How many singers?", "query": "SELECT count(*) FROM singer"},
        {"db_id": "toy", "question": "Names by age", "query": "SELECT name FROM singer ORDER BY age"},
        {"db_id": "toy", "question": "Name and age", "query": "SELECT name, age FROM singer"},
        {"db_id": "toy", "question": "Oldest", "query": "SELECT name FROM singer ORDER BY age DESC LIMIT 1"},
    ]
    return tmp_path, examples


def test_evaluate_end_to_end(toy_spider):
    spider_dir, examples = toy_spider
    preds = {
        0: {"id": 0, "pred_sql": "SELECT COUNT(singer_id) FROM singer", "latency_s": 1.0},  # different text, same result
        1: {"id": 1, "pred_sql": "SELECT name FROM singer", "latency_s": 3.0},              # order wrong
        2: {"id": 2, "pred_sql": "SELECT age, name FROM singers", "latency_s": 2.0},         # bad table
        3: {"id": 3, "pred_sql": "", "latency_s": 2.0},                                      # nothing
    }
    records = evaluate(examples, preds, spider_dir=spider_dir, show_progress=False)
    assert [r["category"] for r in records] == ["correct", "wrong_result", "no_such_table", "empty_prediction"]
    assert records[0]["hardness"] == "easy"

    m = compute_metrics(records, run_name="t", split="dev", n_split=len(examples))
    assert m["n_evaluated"] == 4 and m["n_correct"] == 1 and m["execution_accuracy"] == 0.25
    assert m["by_hardness"]["easy"]["n"] >= 1
    assert m["latency_s"]["p50"] == 2.0
    assert "cost_usd" not in m


def test_gold_failure_is_reported_not_crashed(toy_spider):
    spider_dir, _ = toy_spider
    v = evaluate_example("SELECT nope FROM singer", "SELECT 1", spider_dir / "database" / "toy" / "toy.sqlite")
    assert v["category"] == "gold_error" and not v["correct"]


# ---------------------------------------------------------------- predictions file


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_load_predictions_checks_alignment(tmp_path, toy_spider):
    _, examples = toy_spider
    ok = _write_jsonl(tmp_path / "ok.jsonl", [{"id": 1, "db_id": "toy", "pred_sql": "SELECT 1"}])
    assert set(load_predictions(ok, examples)) == {1}

    for bad_rows in (
        [{"id": 99, "pred_sql": "x"}],                                   # out of range
        [{"id": 0, "pred_sql": "x"}, {"id": 0, "pred_sql": "y"}],         # duplicate
        [{"id": 0, "question": "wrong question", "pred_sql": "x"}],       # misaligned
    ):
        with pytest.raises(ValueError):
            load_predictions(_write_jsonl(tmp_path / "bad.jsonl", bad_rows), examples)
