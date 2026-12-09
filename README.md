# Small-Model Text-to-SQL on a 4 GB GPU

Fine-tuning Qwen2.5-Coder (0.5B / 1.5B) with QLoRA for Text-to-SQL on Spider, entirely on a
laptop GTX 1650, and comparing it against a frontier API model on **accuracy, cost and latency**.

> Status: work in progress. Environment and project skeleton are done; results below are placeholders.

## Problem

Frontier LLMs write good SQL, but every query costs money, adds network latency, and sends your
schema and questions to a third party. Can a small open model, fine-tuned on consumer hardware,
get close enough on accuracy to be the better trade-off for a fixed set of databases?

- **Task:** given a natural-language question and a SQLite database schema, generate a SQL query.
- **Benchmark:** [Spider 1.0](https://yale-lily.github.io/spider): 8,659 training and 1,034 dev
  questions over 166 databases, scored on the dev set.
- **Primary metric:** execution accuracy: the predicted and gold SQL return the same result set.

## Approach

1. **Evaluation harness:** execute predicted and gold SQL on read-only SQLite with timeouts,
   compare result sets, and categorize errors (syntax, unknown table/column, timeout, wrong result).
2. **Baselines:** untuned Qwen2.5-Coder 0.5B and 1.5B, plus a frontier API model, with identical prompts.
3. **QLoRA SFT:** 4-bit NF4 base, LoRA r=16 on all linear layers, fp16, batch 1 with gradient
   accumulation, gradient checkpointing (Unsloth + TRL).
4. **Error analysis and improvements:** schema formatting, and self-correction that retries on SQL errors.
5. **GRPO** with an execution-match reward (on a cloud T4).
6. **Deployment:** merge LoRA, export GGUF, serve locally, Gradio demo.

## Results

_Placeholder: filled in as phases complete. Spider dev, execution accuracy._

| Model | Setup | Exec. accuracy | Easy | Medium | Hard | Extra | Latency p50 (s) | Cost / 1k queries |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-Coder-0.5B-Instruct | zero-shot, 4-bit | – | – | – | – | – | – | $0 (local) |
| Qwen2.5-Coder-1.5B-Instruct | zero-shot, 4-bit | – | – | – | – | – | – | $0 (local) |
| Frontier API model (TBD) | zero-shot | – | – | – | – | – | – | – |
| Qwen2.5-Coder-0.5B + QLoRA SFT | fine-tuned | – | – | – | – | – | – | $0 (local) |
| Qwen2.5-Coder-1.5B + QLoRA SFT | fine-tuned | – | – | – | – | – | – | $0 (local) |
| Qwen2.5-Coder-1.5B + SFT + self-correction | fine-tuned | – | – | – | – | – | – | $0 (local) |
| Qwen2.5-Coder-1.5B + SFT + GRPO | fine-tuned | – | – | – | – | – | – | $0 (local) |

## How to Run

Requires Linux with an NVIDIA GPU (driver supporting CUDA 13.0), Python 3.11, and `gcc`
(Triton compiles kernels at runtime: `sudo apt install build-essential`).

```bash
# 1. Environment
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install -r requirements.txt --index-strategy unsafe-best-match
uv pip install -e . --no-deps

# 2. Model + GPU smoke tests: 0.5B in 4-bit (fp16 compute), one query each
hf download unsloth/Qwen2.5-Coder-0.5B-Instruct-bnb-4bit --local-dir models/qwen2.5-coder-0.5b-instruct-4bit
python scripts/check_gpu.py
python scripts/test_model.py

# 3. Data: Spider questions and SQLite databases (~206 MB download, 1.8 GB extracted)
python scripts/download_data.py

# 4. API keys (only needed for the API baseline)
cp .env.example .env   # then fill in your keys

# 5. Tests
pytest

# 6. Evaluation checker: score the gold SQL against itself (must print 100%)
python -m text2sql.evaluate --self-check
#    ...and score a predictions file (format documented in src/text2sql/evaluate.py)
python -m text2sql.evaluate --pred results/<run>/predictions.jsonl
```

_Training, evaluation and demo commands will be added as each phase lands._

## Hardware

| | |
|---|---|
| GPU | NVIDIA GeForce GTX 1650, 4 GB VRAM (Turing, compute capability 7.5) |
| Precision | fp16 only: no native bf16, no tensor-core bf16 |
| Driver / CUDA | 580.178.04 / CUDA 13.0, PyTorch 2.14.1+cu130 |
| OS | Ubuntu 26.04 LTS |
| Training recipe | QLoRA 4-bit, batch size 1 + gradient accumulation 16, gradient checkpointing |
| Smoke-test VRAM | 0.5B in 4-bit, one generation: 0.45 GB peak allocated (0.68 GB including CUDA context) |

GRPO (Phase 5) runs on a free Kaggle T4 (16 GB). Everything else runs on the machine above.
