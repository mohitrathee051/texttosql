"""prompts: message format, schema DDL, and pulling one SQL statement out of a model response."""

import sqlite3

import pytest

from text2sql.db_utils import get_schema_ddl
from text2sql.prompts import SYSTEM_PROMPT, build_messages, extract_sql, normalize_sql


@pytest.mark.parametrize("raw, expected", [
    ("SELECT count(*) FROM singer", "SELECT count(*) FROM singer"),
    ("select a from t", "select a from t"),
    ("```sql\nSELECT a FROM t;\n```", "SELECT a FROM t"),
    ("```sqlite\nSELECT a FROM t\n```\nThis returns a.", "SELECT a FROM t"),
    ("```sql\nSELECT a FROM t", "SELECT a FROM t"),                       # fence never closed
    ("Here is the query:\nSELECT a FROM t", "SELECT a FROM t"),
    ("To select the names, use: SELECT name FROM t", "SELECT name FROM t"),  # prose "select" skipped
    ("SELECT a FROM t\n\nThis query selects a.", "SELECT a FROM t"),       # explanation after blank line
    ("SELECT 1; SELECT 2", "SELECT 1"),                                     # first statement only
    ("SELECT a FROM t WHERE b = 'x;y'", "SELECT a FROM t WHERE b = 'x;y'"),  # ; inside a string
    ('SELECT a FROM t WHERE b = "x;y";', 'SELECT a FROM t WHERE b = "x;y"'),
    ("WITH c AS (SELECT 1 AS x) SELECT x FROM c", "WITH c AS (SELECT 1 AS x) SELECT x FROM c"),
    ("SELECT a,\n       b\nFROM t\nWHERE c = 1", "SELECT a,\n       b\nFROM t\nWHERE c = 1"),
    ("", ""),
    (None, ""),
])
def test_extract_sql(raw, expected):
    assert extract_sql(raw) == expected


def test_build_messages():
    msgs = build_messages("CREATE TABLE t (a INT);", "How many?")
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert msgs[0]["content"] == SYSTEM_PROMPT
    assert "CREATE TABLE t (a INT);" in msgs[1]["content"] and msgs[1]["content"].endswith("Question: How many?")

    train = build_messages("CREATE TABLE t (a INT);", "How many?", sql="SELECT count(*) FROM t")
    assert train[:2] == msgs and train[2] == {"role": "assistant", "content": "SELECT count(*) FROM t"}


def test_get_schema_ddl(tmp_path):
    path = tmp_path / "toy.sqlite"
    con = sqlite3.connect(path)
    con.executescript("""
        CREATE TABLE singer (singer_id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT);
        CREATE TABLE concert (concert_id INT, singer_id INT REFERENCES singer(singer_id));
        INSERT INTO singer (name) VALUES ('Asha');  -- creates the internal sqlite_sequence table
    """)
    con.commit()
    con.close()

    ddl = get_schema_ddl(path)
    assert "CREATE TABLE singer" in ddl and "REFERENCES singer(singer_id)" in ddl
    assert "sqlite_sequence" not in ddl
    assert ddl.count(";") == 2 and ddl.endswith(";")


@pytest.mark.parametrize("raw, expected", [
    ("SELECT name ,  country ,  age FROM singer", "SELECT name, country, age FROM singer"),
    ("SELECT a FROM t WHERE b IN ( SELECT b FROM u ) ;", "SELECT a FROM t WHERE b IN (SELECT b FROM u)"),
    ("SELECT a\nFROM t\n\nWHERE b  >  2.5;", "SELECT a FROM t WHERE b > 2.5"),
    ("SELECT a FROM t WHERE x = 'a  ,  b' AND y = \"( z )\"",          # quoted text untouched
     "SELECT a FROM t WHERE x = 'a  ,  b' AND y = \"( z )\""),
    ("SELECT a FROM t WHERE x = 'it''s  here'", "SELECT a FROM t WHERE x = 'it''s  here'"),
    ("SELECT count (*) FROM t", "SELECT count (*) FROM t"),
])
def test_normalize_sql(raw, expected):
    assert normalize_sql(raw) == expected
