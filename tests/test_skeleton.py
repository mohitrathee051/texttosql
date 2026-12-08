"""Skeleton sanity tests: the package imports and the SFT configs respect the 4 GB / Turing limits."""

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = sorted((ROOT / "configs").glob("sft_*.yaml"))


def test_package_imports():
    import text2sql

    assert text2sql.__version__


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_sft_config_is_4gb_turing_safe(path):
    cfg = yaml.safe_load(path.read_text())
    assert cfg["model"]["load_in_4bit"] is True
    assert cfg["model"]["dtype"] == "float16"
    assert cfg["training"]["fp16"] is True and cfg["training"]["bf16"] is False
    assert cfg["training"]["per_device_train_batch_size"] == 1
    assert cfg["lora"]["use_gradient_checkpointing"]
    assert 1024 <= cfg["model"]["max_seq_length"] <= 2048
