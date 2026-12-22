"""error_analysis: every kind of wrong result gets the right label."""

import pytest

from text2sql.error_analysis import analyze, report, wrong_result_type

COLUMNS = {"pets": ["PetID", "PetType", "weight"], "owner": ["OwnerID", "PetID", "name"]}


@pytest.mark.parametrize("gold, pred, expected", [
    ("SELECT weight FROM pets", "SELECT weight FROM pets JOIN owner ON pets.PetID = owner.PetID", "wrong_tables"),
    ("SELECT PetID FROM pets EXCEPT SELECT PetID FROM owner",
     "SELECT PetID FROM pets WHERE PetID NOT IN (SELECT PetID FROM owner)", "wrong_structure"),
    ("SELECT max(weight) FROM pets", "SELECT min(weight) FROM pets", "wrong_output"),
    ("SELECT weight FROM pets WHERE PetType = 'cat'", "SELECT weight FROM pets WHERE PetType = 'Cat'", "value_case"),
    ('SELECT weight FROM pets WHERE PetType = "cat"', "SELECT weight FROM pets WHERE PetType = 'Cat'", "value_case"),
    ("SELECT weight FROM pets WHERE PetType = 'cat'", "SELECT weight FROM pets WHERE PetType = 'cats'", "wrong_value"),
    ("SELECT PetID FROM pets WHERE weight > 5", "SELECT PetID FROM pets WHERE weight >= 5", "wrong_filter"),
    ("SELECT count(*) FROM pets GROUP BY PetType", "SELECT count(*) FROM pets GROUP BY weight", "wrong_grouping"),
    ("SELECT PetID FROM pets ORDER BY weight", "SELECT PetID FROM pets ORDER BY weight DESC", "wrong_order_limit"),
    ("SELECT PetType FROM pets", "SELECT DISTINCT PetType FROM pets", "distinct"),
    # aliases, qualifiers, case and quoting are not differences
    ('SELECT T1.weight FROM pets AS T1 WHERE T1.PetType = "cat"', "select WEIGHT from Pets where pettype = 'cat'", "other"),
    ("SELECT weight FROM pets", "SELECT weight FROM (", "other"),  # not parseable
])
def test_wrong_result_type(gold, pred, expected):
    assert wrong_result_type(gold, pred, COLUMNS) == expected


def test_analyze_and_report():
    def record(i, category, pred="SELECT weight FROM pets"):
        return {"id": i, "db_id": "pets_1", "question": "q?", "hardness": "easy", "gold_sql": "SELECT PetID FROM pets",
                "pred_sql": pred, "correct": category == "correct", "category": category,
                "error": "no such column: x" if category == "no_such_column" else None}

    counts, by_type = analyze([record(0, "correct"), record(1, "wrong_result"), record(2, "no_such_column")],
                              lambda db_id: COLUMNS)
    assert counts["n_wrong"] == 2
    assert {k: c["total"] for k, c in counts["types"].items()} == {"wrong_output": 1, "no_such_column": 1}
    assert counts["databases"]["pets_1"] == {"wrong": 2, "n": 3, "accuracy": 0.3333}
    text = report("demo", counts, by_type)
    assert "| wrong_output | 1 | 1 | 0 | 0 | 0 |" in text and "`no such column: x`" in text
