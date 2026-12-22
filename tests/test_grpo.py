"""GRPO: the execution reward, the choice of training questions and the config checks (no GPU)."""

import json
import sqlite3

import pytest
import yaml

from text2sql.db_utils import ROOT
from text2sql.reward import is_trivial, make_execution_reward
from text2sql.train_grpo import build_rows, load_grpo_config, questions_per_step, trend

GOLD = "SELECT name FROM singer WHERE pet = 'dog'"


@pytest.fixture
def spider(tmp_path):
    folder = tmp_path / "database" / "toy"
    folder.mkdir(parents=True)
    con = sqlite3.connect(folder / "toy.sqlite")
    con.executescript("""
        CREATE TABLE singer (id INTEGER, name TEXT, pet TEXT, age INTEGER);
        INSERT INTO singer VALUES (1, 'Asha', 'dog', 30), (2, 'Ben', 'cat', 25), (3, 'Chen', 'dog', 41);
    """)
    con.commit()
    con.close()
    return tmp_path


def reward(spider, *answers, gold=GOLD, **kwargs):
    completions = [[{"role": "assistant", "content": a}] for a in answers]  # the format trl passes
    n = len(answers)
    return make_execution_reward(spider)(completions=completions, db_id=["toy"] * n, gold_sql=[gold] * n, **kwargs)


def test_reward_levels(spider):
    assert reward(spider,
                  "SELECT name FROM singer WHERE id IN (1, 3)",  # different SQL, same result
                  "```sql\nSELECT name FROM singer WHERE pet = 'dog';\n```",
                  "SELECT name FROM singer WHERE pet = 'Dog'",   # case is corrected as in the pipeline
                  "SELECT name FROM singer",                     # runs, wrong rows
                  "SELECT nme FROM singer",                      # does not run
                  "",
                  "DROP TABLE singer") == [1.0, 1.0, 1.0, 0.2, 0.0, 0.0, 0.0]


def test_reward_checks_order_only_with_order_by(spider):
    gold = "SELECT name FROM singer ORDER BY age"
    assert reward(spider, "SELECT name FROM singer ORDER BY age DESC", gold=gold) == [0.2]
    assert reward(spider, "SELECT name FROM singer ORDER BY age DESC", gold="SELECT name FROM singer") == [1.0]


def test_reward_stops_runaway_queries(spider):
    endless = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT count(*) FROM n"
    assert reward(spider, endless, endless) == [0.0, 0.0]


def test_reward_logs_shares(spider):
    logged = {}
    reward(spider, GOLD, "SELECT name FROM singer", "SELECT 1 FROM nope", GOLD, log_metric=logged.__setitem__)
    assert logged == {"sql_correct": 0.5, "sql_runs": 0.75}


def test_unfinished_answers_score_zero(spider):
    completions = [GOLD, GOLD, ""]
    f = make_execution_reward(spider, end_tokens={9})
    assert f(completions=completions, db_id=["toy"] * 3, gold_sql=[GOLD] * 3,
             completion_ids=[[5, 6, 9], [5, 6, 7], []]) == [1.0, 0.0, 0.0]


@pytest.mark.parametrize("rows, trivial", [
    ([], True), ([(0,)], True), ([(None, "")], True), ([(0,), (3,)], False), ([("a",)], False)])
def test_is_trivial(rows, trivial):
    assert is_trivial(rows) is trivial


class FakeTokenizer:
    def apply_chat_template(self, messages, **_):
        return {"input_ids": " ".join(m["content"] for m in messages).split()}


def test_build_rows_drops_unusable_questions(spider):
    def ex(sql, question="q"):
        return {"db_id": "toy", "question": question, "query": sql}

    examples = [ex("SELECT name FROM singer WHERE pet = 'dog' AND age > 18"),  # kept
                ex("SELECT count(*) FROM singer"),                             # easy
                ex("SELECT name FROM singer WHERE pet = 'fish' AND age > 18"),  # empty result
                ex("SELECT nope FROM singer WHERE pet = 'dog' AND age > 18"),  # gold fails
                ex("SELECT name FROM singer WHERE pet = 'dog' AND age > 18", "long " * 500)]
    rows, stats = build_rows(examples, FakeTokenizer(), spider, 200, ["medium", "hard", "extra"])
    assert [r["gold_sql"] for r in rows] == [examples[0]["query"]]
    assert [m["role"] for m in rows[0]["prompt"]] == ["system", "user"]
    assert stats["dropped"] == {"hardness": 1, "trivial_result": 1, "gold_fails_or_slow": 1, "prompt_too_long": 1}


def test_trend():
    log = [{"reward": r} for r in (0.1, 0.3, 0.5, 0.5, 0.5, 0.5, 0.6, 0.8)] + [{"train_runtime": 5}]
    assert trend(log, "reward") == (pytest.approx(0.2), pytest.approx(0.7))
    assert trend(log[:3], "reward") is None


@pytest.mark.parametrize("name, per_step", [("grpo_1.5b_colab.yaml", 8), ("grpo_0.5b.yaml", 2)])
def test_configs_load(name, per_step):
    assert questions_per_step(load_grpo_config(ROOT / "configs" / name)["training"]) == per_step


@pytest.mark.parametrize("section, key, value", [
    ("training", "bf16", True), ("training", "per_device_train_batch_size", 6), ("training", "max_steps", -1),
    ("model", "max_seq_length", 1024)])
def test_bad_configs_are_refused(tmp_path, section, key, value):
    cfg = yaml.safe_load((ROOT / "configs" / "grpo_1.5b_colab.yaml").read_text())
    cfg[section][key] = value
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(SystemExit):
        load_grpo_config(path)


def test_notebook_is_clean():
    nb = json.loads((ROOT / "notebooks" / "colab_train_grpo.ipynb").read_text())
    assert all(not c.get("outputs") for c in nb["cells"])
