"""value_fix: only the case of a filter value changes, and only when the database is unambiguous."""

import sqlite3

import pytest

from text2sql.db_utils import get_columns
from text2sql.value_fix import fix_value_case


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "toy.sqlite"
    con = sqlite3.connect(path)
    con.executescript("""
        CREATE TABLE pets (PetID INTEGER, PetType TEXT, Owner TEXT, Year INTEGER);
        CREATE TABLE shows (Title TEXT, Star TEXT);
        INSERT INTO pets VALUES (1, 'dog', 'Asha', 2014), (2, 'cat', 'ASHA', 2015), (3, 'cat', 'O''Neil', 2015);
        INSERT INTO shows VALUES ('Dog', 'Ben'), ('Cat', 'ben');
    """)
    con.commit()
    con.close()
    return path


@pytest.mark.parametrize("sql, expected", [
    ("SELECT count(*)  FROM pets WHERE PetType = 'Dog'", "SELECT count(*)  FROM pets WHERE PetType = 'dog'"),
    ('SELECT PetID FROM pets AS T1 WHERE T1.PetType != "DOG"', "SELECT PetID FROM pets AS T1 WHERE T1.PetType != 'dog'"),
    ("SELECT PetID FROM pets WHERE PetType IN ('Dog', 'cat')", "SELECT PetID FROM pets WHERE PetType IN ('dog', 'cat')"),
    ("SELECT PetID FROM pets WHERE Owner = 'O''NEIL'", "SELECT PetID FROM pets WHERE Owner = 'O''Neil'"),
])
def test_case_is_fixed(db, sql, expected):
    fixed, changes = fix_value_case(sql, db, get_columns(db))
    assert fixed == expected and len(changes) == 1


@pytest.mark.parametrize("sql", [
    "SELECT PetID FROM pets WHERE PetType = 'dog'",      # already right
    "SELECT PetID FROM pets WHERE PetType = 'horse'",    # not in the database
    "SELECT PetID FROM pets WHERE Owner = 'asha'",       # two spellings: Asha, ASHA
    "SELECT PetID FROM pets WHERE Year = '2014'",        # number column
    "SELECT PetID FROM pets WHERE nope = 'Dog'",         # unknown column
    "SELECT 'Dog', PetID FROM pets WHERE PetType LIKE 'Dog'",  # LIKE ignores case anyway
    "SELECT PetID FROM pets JOIN shows WHERE PetType = 'Dog' AND Title = 'Dog'",  # Title needs 'Dog'
    "SELECT PetID FROM (",                               # not parseable
    "",
])
def test_left_alone(db, sql):
    assert fix_value_case(sql, db, get_columns(db)) == (sql, {})
