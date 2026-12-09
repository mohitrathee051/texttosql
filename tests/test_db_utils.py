"""db_utils: safe, read-only SQL execution with timeouts and error categories."""

import sqlite3

import pytest

from text2sql.db_utils import classify_error, clean_sql, execute


@pytest.fixture
def toy_db(tmp_path):
    path = tmp_path / "toy.sqlite"
    con = sqlite3.connect(path)
    con.executescript("""
        CREATE TABLE singer (singer_id INTEGER PRIMARY KEY, name TEXT, country TEXT, age INTEGER);
        CREATE TABLE concert (concert_id INTEGER PRIMARY KEY, singer_id INTEGER, year INTEGER);
        INSERT INTO singer VALUES (1, 'Asha', 'India', 30), (2, 'Ben', 'UK', 25), (3, 'Chen', 'China', 41);
        INSERT INTO concert VALUES (1, 1, 2014), (2, 1, 2015), (3, 3, 2015);
        CREATE TABLE messy (txt TEXT);
        INSERT INTO messy VALUES (CAST(X'C328' AS TEXT));  -- invalid UTF-8
    """)
    con.commit()
    con.close()
    return path


def test_select_returns_rows(toy_db):
    r = execute(toy_db, "SELECT name FROM singer ORDER BY age")
    assert r.ok and r.rows == [("Ben",), ("Asha",), ("Chen",)]


def test_trailing_semicolons_and_whitespace_are_ignored(toy_db):
    assert execute(toy_db, "  SELECT count(*) FROM singer ;; \n").rows == [(3,)]


@pytest.mark.parametrize("sql, category", [
    ("", "empty_prediction"),
    ("   ;  ", "empty_prediction"),
    ("SELEC name FROM singer", "syntax_error"),
    ("SELECT name FROM singer WHERE", "syntax_error"),
    ("SELECT name FROM singers", "no_such_table"),
    ("SELECT nme FROM singer", "no_such_column"),
    ("SELECT singer_id FROM singer JOIN concert ON singer.singer_id = concert.singer_id", "ambiguous_column"),
    ("SELECT 1; SELECT 2", "other_error"),
])
def test_error_categories(toy_db, sql, category):
    r = execute(toy_db, sql)
    assert not r.ok and r.category == category


def test_database_is_read_only(toy_db):
    r = execute(toy_db, "DROP TABLE singer")
    assert not r.ok and r.category == "other_error" and "readonly" in r.error
    assert execute(toy_db, "SELECT count(*) FROM singer").rows == [(3,)]  # still there


def test_timeout_stops_runaway_query(toy_db):
    infinite = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT count(*) FROM c"
    r = execute(toy_db, infinite, timeout_s=0.3)
    assert r.category == "timeout" and r.elapsed_s < 5


def test_row_cap(toy_db):
    r = execute(toy_db, "SELECT * FROM singer", max_rows=2)
    assert r.category == "too_many_rows"
    assert execute(toy_db, "SELECT * FROM singer", max_rows=3).ok


def test_invalid_utf8_does_not_crash(toy_db):
    r = execute(toy_db, "SELECT txt FROM messy")
    assert r.ok and len(r.rows) == 1


def test_missing_database_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        execute(tmp_path / "nope.sqlite", "SELECT 1")


def test_helpers():
    assert clean_sql(" SELECT 1;\n ") == "SELECT 1"
    assert classify_error("interrupted") == "timeout"
    assert classify_error("weird thing") == "other_error"
