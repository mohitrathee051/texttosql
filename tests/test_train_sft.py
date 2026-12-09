"""train_sft: config checks and loss masking (the model only learns the SQL answer)."""

from pathlib import Path

import pytest
import yaml

from text2sql.db_utils import ROOT
from text2sql.train_sft import load_config, tokenize_example

TOKENIZER_DIR = ROOT / "models" / "qwen2.5-coder-0.5b-instruct-4bit"


@pytest.mark.parametrize("name", ["sft_0.5b.yaml", "sft_1.5b.yaml"])
def test_configs_load(name):
    cfg = load_config(ROOT / "configs" / name)
    assert cfg["training"]["fp16"] is True and cfg["training"]["bf16"] is False


def test_bf16_config_is_refused(tmp_path):
    cfg = yaml.safe_load((ROOT / "configs" / "sft_0.5b.yaml").read_text())
    cfg["training"]["bf16"] = True
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(SystemExit):
        load_config(path)


@pytest.mark.skipif(not TOKENIZER_DIR.is_dir(), reason="local model not downloaded")
def test_loss_only_on_answer():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TOKENIZER_DIR)
    ids, labels = tokenize_example(tok, "CREATE TABLE t (a int);", "How many rows?",
                                   "SELECT count(*) FROM t", completion_only=True)
    assert len(ids) == len(labels)
    learned = tok.decode([i for i, lab in zip(ids, labels) if lab != -100])
    assert learned.startswith("SELECT count(*) FROM t<|im_end|>")
    assert "How many rows?" in tok.decode([i for i, lab in zip(ids, labels) if lab == -100])
    _, all_labels = tokenize_example(tok, "CREATE TABLE t (a int);", "How many rows?",
                                     "SELECT count(*) FROM t", completion_only=False)
    assert -100 not in all_labels
