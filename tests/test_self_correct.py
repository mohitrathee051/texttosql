"""self_correct: schema hints, the retry loop and the before/after bookkeeping (no GPU needed)."""

import sqlite3

import pytest

from text2sql.db_utils import execute, get_columns, get_schema_ddl
from text2sql.prompts import build_correction_messages, build_messages
from text2sql.self_correct import correct_one, error_hint, merge, summarize

QUESTION = "Which singers performed in 2014?"
BAD = "SELECT T2.name FROM concert AS T1 JOIN singer_in_concert AS T2 ON T1.concert_id = T2.concert_id"
GOOD = "SELECT name FROM singer"


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "toy.sqlite"
    con = sqlite3.connect(path)
    con.executescript("""
        CREATE TABLE singer (Singer_ID INTEGER PRIMARY KEY, Name TEXT, PetType TEXT);
        CREATE TABLE concert (concert_ID INTEGER PRIMARY KEY, Year INTEGER);
        CREATE TABLE singer_in_concert (concert_ID INTEGER, Singer_ID INTEGER);
        INSERT INTO singer VALUES (1, 'Asha', 'cat');
    """)
    con.commit()
    con.close()
    return path


class FakeModel:
    """Returns the given replies in order and remembers what it was asked."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def __call__(self, messages, temperature, seed):
        self.calls.append((messages, temperature, seed))
        return {"raw_output": self.replies.pop(0), "latency_s": 2.0, "input_tokens": 100, "output_tokens": 10}


def run(db, model, **kwargs):
    return correct_one(model, schema=get_schema_ddl(db), question=QUESTION, columns=get_columns(db), db_file=db,
                       failed_sql=BAD, error=execute(db, BAD).error, **kwargs)


def test_get_columns(db):
    assert get_columns(db) == {"singer": ["Singer_ID", "Name", "PetType"], "concert": ["concert_ID", "Year"],
                               "singer_in_concert": ["concert_ID", "Singer_ID"]}


@pytest.mark.parametrize("sql, expected", [
    (BAD, "T2 is the table singer_in_concert, which only has the columns concert_ID, Singer_ID. "
          "The column name is in the table singer. The query has to join it."),
    ("SELECT T2.name FROM singer AS T1 JOIN singer_in_concert AS T2 ON T1.singer_id = T2.singer_id",
     "T2 is the table singer_in_concert, which only has the columns concert_ID, Singer_ID. "
     "The column name is in the table singer (T1)."),
    ("SELECT name FROM singer WHERE pet_type = 'cat'",
     "No table has a column named pet_type. Similar columns: singer.PetType."),
    ("SELECT name FROM singer EXCEPT SELECT name FROM concert",
     "The table concert only has the columns concert_ID, Year. The column name is in the table singer."),
    ("SELECT T9.name FROM singer AS T1", "T9 is not defined in the FROM clause. The column name is in the table singer (T1)."),
    ("SELECT * FROM singers", "The tables in this database are singer, concert, singer_in_concert."),
    ("SELECT concert_ID FROM concert AS T1 JOIN singer_in_concert AS T2 ON T1.concert_ID = T2.concert_ID",
     "More than one joined table has the column concert_ID. Put a table alias in front of it, like T1.concert_ID."),
    ("SELECT name FROM singer WHERE count(*) > 1",
     "Aggregates such as count(*) are not allowed in WHERE. Use GROUP BY with HAVING."),
    ("SELEC name FROM singer", ""),
])
def test_hints_for_real_sqlite_errors(db, sql, expected):
    assert error_hint(sql, execute(db, sql).error, get_columns(db)) == expected


def test_hint_handles_newer_sqlite_wording(db):
    error = 'no such column: "name" - should this be a string literal in single-quotes?'
    assert error_hint("SELECT name FROM concert", error, get_columns(db)) == \
        "The column name is in the table singer. The query has to join it."


def test_feedback_stops_at_the_first_sql_that_runs(db):
    model = FakeModel(GOOD, "never used")
    sql, attempts = run(db, model)
    assert sql == GOOD and len(attempts) == 1 and attempts[0]["error"] is None
    messages, temperature, _ = model.calls[0]
    assert temperature == 0.0
    assert messages[:3] == build_messages(get_schema_ddl(db), QUESTION, BAD)
    assert "no such column: T2.name" in messages[3]["content"] and "in the table singer" in messages[3]["content"]


def test_later_rounds_get_the_newest_error_and_sample(db):
    model = FakeModel("SELECT nme FROM singer", GOOD)
    sql, attempts = run(db, model)
    assert sql == GOOD and len(attempts) == 2
    messages, temperature, seed = model.calls[1]
    assert temperature > 0 and seed != model.calls[0][2]
    assert "SELECT nme FROM singer" == messages[2]["content"] and "no such column: nme" in messages[3]["content"]


def test_resample_never_shows_the_error(db):
    model = FakeModel(BAD, GOOD)
    run(db, model, method="resample")
    assert all(m == build_messages(get_schema_ddl(db), QUESTION) and t > 0 for m, t, _ in model.calls)


def test_original_sql_is_kept_when_every_round_fails(db):
    sql, attempts = run(db, FakeModel(BAD, "", BAD), max_rounds=3)
    assert sql == BAD and [a["round"] for a in attempts] == [1, 2, 3]


def test_merge_adds_up_the_cost_of_all_attempts(db):
    original = {"id": 7, "pred_sql": BAD, "raw_output": BAD, "latency_s": 4.0, "input_tokens": 300, "output_tokens": 20}
    sql, attempts = run(db, FakeModel(BAD, GOOD))
    merged = merge(original, sql, attempts)
    assert (merged["latency_s"], merged["input_tokens"], merged["output_tokens"]) == (8.0, 500, 40)
    assert merged["pred_sql"] == merged["raw_output"] == GOOD and original["pred_sql"] == BAD


def test_summary_counts():
    def record(i, category):
        return {"id": i, "correct": category == "correct", "category": category}

    records = [record(0, "correct"), record(1, "correct"), record(2, "wrong_result"), record(3, "no_such_column")]
    attempt = {"latency_s": 3.0}
    retried = {1: {"attempts": [attempt, attempt]}, 2: {"attempts": [attempt]}, 3: {"attempts": [attempt] * 3}}
    s = summarize(records, retried)
    assert (s["failed_before"], s["now_correct"], s["now_runs_but_wrong"], s["still_failing"]) == (3, 1, 1, 1)
    assert s["n_correct_before"] == 1 and s["accuracy_before"] == 0.25
    assert s["correct_by_round"] == {2: 1} and s["retry_seconds_mean"] == 6.0


def test_correction_prompt_without_hint():
    text = build_correction_messages("s", "q", "SELEC 1", "syntax error")[-1]["content"]
    assert "Hint" not in text and "Error: syntax error" in text
