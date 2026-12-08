# CLAUDE.md

Portfolio project: fine-tune a small open LLM (Qwen2.5-Coder 0.5B / 1.5B) for Text-to-SQL with
QLoRA, fully on a local 4 GB GPU, then compare it with a frontier API model on **execution
accuracy, cost and latency** on Spider dev.

## Hardware constraints (non-negotiable)

- GPU: **GTX 1650, 4 GB VRAM** (3.63 GB usable), Turing **sm_75**, **no bf16, no tensor cores**.
- **fp16 only, never bf16.** Pass `dtype=torch.float16` and `fp16=True, bf16=False` explicitly.
  Do not trust auto-detection: without Unsloth imported, `torch.cuda.is_bf16_supported()` returned
  **True** on this card (emulated support).
- **QLoRA 4-bit (NF4) only.** `per_device_train_batch_size=1` + gradient accumulation,
  `use_gradient_checkpointing="unsloth"`, `optim="adamw_8bit"`, max_seq_length 1024–2048.
- Models: `unsloth/Qwen2.5-Coder-0.5B-Instruct` (debugging / fast iteration),
  `unsloth/Qwen2.5-Coder-1.5B-Instruct` (main model).
- Before any long 1.5B run, do a ~20-step dry run and check peak VRAM.
- Machine also has 14 GB system RAM. Keep `dataloader_num_workers` small.

## Environment

- Native Ubuntu 26.04 (not WSL). Driver 580.178.04, CUDA 13.0. `gcc` is required:
  Triton compiles a C launcher at runtime, and Unsloth's kernels fail without it.
- `uv` venv at `.venv/` with Python 3.11. Run things with `.venv/bin/python` or activate it.
- PyTorch **2.14.1+cu130** from the PyTorch index (its arch list includes sm_75). unsloth
  2026.12.5 requires `torch<2.15`. Do not upgrade torch casually.
- Reinstall: `uv pip install -r requirements.txt --index-strategy unsafe-best-match`
  (`unsafe-best-match` is required: torch comes from the PyTorch index, everything else from
  PyPI; the default strategy pulls stale packages like urllib3 1.x from the PyTorch mirror).
  `requirements-lock.txt` is the full freeze. Then `uv pip install -e . --no-deps`.
- **`import unsloth` must come before transformers / trl / peft** in any model-touching module.
- Harmless noise: `HF_HUB_ENABLE_HF_TRANSFER` deprecation warning, and an
  "Enum subclass ... register_constant" warning from torchao.
- Smoke test: `python scripts/check_gpu.py` (0.5B 4-bit load + generation: 0.45 GB peak
  allocated, 0.53 GB reserved, about 15 tok/s).

## Secrets

- API keys (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, optional `WANDB_API_KEY`, `HF_TOKEN`) live
  **only** in the project `.env`, loaded with python-dotenv. Never export them system-wide, never
  write them to logs, configs or results. `.env` is gitignored, and `.env.example` holds the placeholders.

## Layout

```
data/raw/spider/       Spider 1.0 (gitignored): train_spider/train_others/dev/test.json,
                       tables.json, database/<db_id>/<db_id>.sqlite, test_database/
data/processed/        derived datasets (gitignored)
scripts/               check_gpu.py, download_data.py
src/text2sql/          prompts, db_utils, evaluate, baseline_api, train_sft, infer (stubs: see docstrings)
configs/               sft_0.5b.yaml, sft_1.5b.yaml
results/               metrics JSON + charts (committed: these are the portfolio output)
outputs/               checkpoints / adapters (gitignored)
app/                   Gradio demo (Phase 6)
notebooks/, tests/
```

## Data facts (Spider 1.0, official zip from yale-lily.github.io/spider)

- train_spider 7,000 + train_others 1,659 = 8,659 train; dev 1,034; test 2,147.
  166 train/dev DBs, 206 test DBs.
- Token lengths (Qwen tokenizer, full CREATE TABLE DDL + question + gold SQL in chat template):
  dev max **997**; train_spider p95 1330 / p99 2180 / max 2317 (11.8% > 1024, 2.3% > 1536).
  Configs therefore use 2048 (0.5B) and 1536 (1.5B), and **drop** over-long training examples
  instead of truncating them (truncation would cut the SQL target).

## Conventions

- One prompt format for every model (`prompts.py`): a fair comparison needs identical prompts.
- Databases are always opened **read-only** (`file:...?mode=ro`) with a timeout (`db_utils.py`).
- Predictions are JSONL in the format documented in `evaluate.py`. Every run writes
  `results/<run_name>/metrics.json`.
- Downloaded data is untrusted: never execute files from `data/raw/` (e.g. Spider ships a
  `change_date.py` inside `database/inn_1/`).

## Plan

- **Phase 1: evaluation harness.** Run predicted and gold SQL on SQLite, compare result sets,
  timeouts, error categories, Spider hardness breakdown.
- **Phase 2: baselines.** Untuned 0.5B / 1.5B and a frontier API model; record accuracy, cost, latency.
- **Phase 3: QLoRA SFT** on Spider train.
- **Phase 4: error analysis and improvements.** Schema formatting, self-correction on SQL errors.
- **Phase 5: GRPO** with an execution-match reward (on a Kaggle T4, **not locally**).
- **Phase 6: deployment.** Merge LoRA, export GGUF, serve locally, Gradio demo, final README with results.

Current status: environment and skeleton done (Phase 0). Phase 1 not started.
