"""hardness: Spider difficulty labels, checked on small examples and against the official dev counts."""

import json
from collections import Counter

import pytest

from text2sql.db_utils import SPIDER_DIR
from text2sql.hardness import hardness


@pytest.mark.parametrize("sql, level", [
    ("SELECT count(*) FROM singer", "easy"),
    ("SELECT name FROM singer WHERE age > 30", "easy"),
    ("SELECT name, country, age FROM singer ORDER BY age DESC", "medium"),
    ("SELECT T2.name FROM concert AS T1 JOIN stadium AS T2 ON T1.stadium_id = T2.stadium_id WHERE T1.year = 2014", "medium"),
    ("SELECT name FROM singer WHERE age > (SELECT avg(age) FROM singer)", "hard"),
    ("SELECT name FROM singer WHERE country = 'UK' UNION SELECT name FROM singer WHERE age < 20", "hard"),
    ("SELECT count(*) FROM singer WHERE singer_id NOT IN (SELECT singer_id FROM singer_in_concert)", "extra"),
    ("SELECT T2.name FROM concert AS T1 JOIN stadium AS T2 ON T1.stadium_id = T2.stadium_id "
     "GROUP BY T1.stadium_id ORDER BY count(*) DESC LIMIT 1", "extra"),
    ("this is not sql", "unknown"),
])
def test_examples(sql, level):
    assert hardness(sql) == level


@pytest.mark.skipif(not (SPIDER_DIR / "dev.json").exists(), reason="Spider not downloaded")
def test_dev_distribution_matches_official_spider_counts():
    dev = json.loads((SPIDER_DIR / "dev.json").read_text())
    counts = Counter(hardness(ex["query"]) for ex in dev)
    assert counts == {"easy": 248, "medium": 446, "hard": 174, "extra": 166}
