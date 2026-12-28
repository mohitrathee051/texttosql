# CLAUDE.md

Portfolio project: fine-tune a small open LLM (Qwen2.5-Coder 0.5B / 1.5B) for Text-to-SQL with
QLoRA, fully on a local 4 GB GPU, and measure **execution accuracy and latency** on Spider dev,
optionally against a big model served by Groq.

## Working setup

### Project
- Text-to-SQL: fine-tune `Qwen2.5-Coder-0.5B-Instruct` (4-bit) with Unsloth + QLoRA on
  Spider 1.0, fully on the local GPU. Configs must stay 4 GB-VRAM safe.
- Python 3.11 in a uv venv at `.venv/`. Local model: `models/qwen2.5-coder-0.5b-instruct-4bit`.
- Inference and evaluation are **100% local**. Training runs either locally (GTX 1650: ~8 h for the
  0.5B, 155 tokens/s) or on a free Google Colab T4 through the VS Code Colab extension
  (`notebooks/colab_train_sft.ipynb`, `configs/*_colab.yaml`: same settings, ~24 min for the 0.5B,
  ~3,200 tokens/s). No OpenAI or Anthropic API keys are needed or available.

### Git and GitHub
- Repo: https://github.com/mohitrathee051/texttosql, branch `main`,
  remote `origin` = `https://mohitrathee051@github.com/mohitrathee051/texttosql.git`.
- Commit identity: `mohitrathee051 <mohitrathee051@gmail.com>` (already set in this repo's local
  git config). **Never change `git config user.name` / `user.email`**, and never use any other
  GitHub account. "denhousegroup" was used by mistake once and history had to be rewritten.
- **No `Co-Authored-By` or any other attribution trailer** in commit messages or PR descriptions.
  This is enforced in `.claude/settings.json` (`attribution.commit` / `attribution.pr` = `""`,
  `sessionUrl` = false).
- Small, clearly named commits. **Ask before every `git push`**, and never force-push without asking.

### Secrets and API keys
- `.env` is gitignored and holds secrets. **Never print, commit or copy key values anywhere**
  (logs, configs, results, chat). `.env.example` lists the variable names only.
- All keys are optional, loaded with python-dotenv from `.env` only (never exported system-wide):
  - `GROQ_API_KEY`: optional big-model baseline or synthetic data. Use the OpenAI Python SDK with
    `base_url="https://api.groq.com/openai/v1"`. **Code must still work when the key is missing**:
    skip the Groq step with a clear message, don't crash.
  - `HF_TOKEN`: optional, only for faster Hugging Face downloads.
  - `WANDB_API_KEY`: optional, for W&B logging (configs use `report_to: wandb`).

### How to work with me
- I'm learning: explain things simply, and before running anything risky say briefly what the
  command does.
- When something fails, show the key error line and the fix. Don't retry silently.

## Locations

- Project root: `~/Desktop/projects/texttosql` (`/home/mohitrathee051/Desktop/projects/texttosql`).
- Local model: `models/qwen2.5-coder-0.5b-instruct-4bit`, Unsloth's pre-quantized 4-bit
  Qwen2.5-Coder-0.5B-Instruct, downloaded with the hf CLI. `models/` (including the hf CLI's
  `.cache/` inside it) is gitignored. Scripts resolve `models/...` paths relative to the project
  root and load from disk, with no Hub download (verified with `HF_HUB_OFFLINE=1`).
  The 1.5B model is used by Hub id (`unsloth/Qwen2.5-Coder-1.5B-Instruct`); Unsloth downloaded
  it once into `~/.cache/huggingface`.

## Hardware constraints (non-negotiable)

- GPU: **GTX 1650, 4 GB VRAM** (3.63 GB usable), Turing **sm_75**, **no bf16, no tensor cores**.
- **fp16 only, never bf16.** Always pass `dtype=torch.float16` to
  `FastLanguageModel.from_pretrained` and `fp16=True, bf16=False` to the trainer. Never use
  `dtype=None` or any other auto-detection: without Unsloth imported,
  `torch.cuda.is_bf16_supported()` returned **True** on this card (emulated support), and the
  local model's `config.json` declares `torch_dtype: bfloat16`. With explicit fp16, the loaded
  model is verified to be all fp16: non-quantized params fp16, NF4 layers with
  `compute_dtype=float16`.
- **QLoRA 4-bit (NF4) only.** `per_device_train_batch_size=1` + gradient accumulation,
  `use_gradient_checkpointing="unsloth"`, `optim="adamw_8bit"`, max_seq_length 1024–2048.
- Models: `unsloth/Qwen2.5-Coder-0.5B-Instruct` (debugging / fast iteration),
  `unsloth/Qwen2.5-Coder-1.5B-Instruct` (main model).
- Before any long 1.5B run, do a ~20-step dry run and check peak VRAM.
- Machine also has 14 GB system RAM. Keep `dataloader_num_workers` small.

## Environment

- Native Ubuntu 26.04 (not WSL). Driver 580.196.07, CUDA 13.0. `gcc` is required:
  Triton compiles a C launcher at runtime, and Unsloth's kernels fail without it.
  After a kernel upgrade, `apt upgrade` can hold back the matching NVIDIA module (phased update),
  leaving `nvidia-smi` failing. Fix: `sudo apt install linux-modules-nvidia-580-open-generic-hwe-26.04
  nvidia-driver-580-open`, reboot, then `python scripts/check_gpu.py`.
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
- Smoke tests (both default to the local 0.5B model; pass a folder or Hub id to override):
  - `python scripts/check_gpu.py`: torch/CUDA, Triton kernel, 4-bit load, generation, and the
    SQL executed on a toy SQLite DB. Result: 0.454 GB peak allocated, 0.531 GB reserved,
    0.68 GB device total, 15–30 tok/s.
  - `python scripts/test_model.py [model]`: one customers/orders question, which prints GPU,
    SQL, generation time and peak VRAM.

## Layout

```
data/raw/spider/       Spider 1.0 (gitignored): train_spider/train_others/dev/test.json,
                       tables.json, database/<db_id>/<db_id>.sqlite, test_database/
data/processed/        derived datasets (gitignored)
models/                local model downloads (gitignored): qwen2.5-coder-0.5b-instruct-4bit/
scripts/               check_gpu.py, test_model.py, test_groq.py, download_data.py
src/text2sql/          db_utils, hardness, evaluate (Phase 1); prompts, infer, baseline_api
                       (Phase 2); train_sft (Phase 3); self_correct, value_fix,
                       error_analysis (Phase 4); reward, train_grpo (Phase 5)
configs/               sft_0.5b.yaml, sft_1.5b.yaml (laptop); sft_0.5b_colab.yaml,
                       sft_1.5b_colab.yaml (Colab T4, same settings); grpo_1.5b_colab.yaml,
                       grpo_0.5b.yaml (laptop, --dry-run only)
results/               metrics JSON + charts (committed: these are the portfolio output)
outputs/               checkpoints / adapters (gitignored)
app/                   Gradio demo (Phase 6)
notebooks/, tests/
```

## Data facts (Spider 1.0, official zip from yale-lily.github.io/spider)

- train_spider 7,000 + train_others 1,659 = 8,659 train; dev 1,034; test 2,147.
  166 train/dev DBs, 206 test DBs.
- The databases of train_others.json have tables but **no rows**: fine for SFT, useless for anything
  that compares results (every query returns nothing).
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

- **Phase 1: evaluation harness. DONE.** `python -m text2sql.evaluate --pred <file>` (format in
  `evaluate.py`) or `--self-check`. Writes `results/<run>/metrics.json` + `per_example.jsonl`.
  - Comparison follows the Spider test-suite rules: multiset of rows, order only if gold has
    ORDER BY, column permutations allowed, floats rounded to 6 decimals.
  - `hardness.py` reproduces the official eval_hardness rules, including its count_agg quirks
    (NOT conditions count as aggregates, HAVING aggregates don't). Dev counts match the
    official 248/446/174/166 exactly (pinned in tests).
  - Gold self-check: 1,034/1,034 = 100% in about 6 s. Negative control (each question given another
    question's gold SQL, same DB): 4.2% still "correct". These are equivalent SQL
    (`> 2013` vs `>= 2014`) or coincidences (two different counts that both equal 2), a known
    limit of execution accuracy that affects all models equally.
- **Phase 2: baselines.** Untuned 0.5B / 1.5B locally; optionally a big model via Groq (only if
  `GROQ_API_KEY` is set). Record accuracy, latency and, for Groq, cost.
  - `prompts.py` (`PROMPT_VERSION = "v1-ddl"`): full CREATE TABLE DDL from `sqlite_master` +
    question, one fixed system prompt, `extract_sql` for the reply.
  - `python -m text2sql.infer --model <folder|hub id> [--adapter <dir>] --run-name <name>`:
    greedy decoding, batch 1, writes `results/<name>/predictions.jsonl` + `run_config.json`,
    then evaluates. Resumes after Ctrl+C (re-run without `--overwrite`).
  - **Untuned 0.5B (`results/base_0.5b`): 456/1,034 = 44.1%** (easy 66.1 / medium 45.1 /
    hard 34.5 / extra 18.7), mean 1.43 s/q, ~25 min. Main failure is schema grounding:
    354 `no_such_column` (212 use the wrong table alias, e.g. `concert.Name` for
    `concert_Name`), 182 wrong results, only 9 syntax errors. Questions whose gold SQL has a
    JOIN: 25.2%; without: 56.4%.
  - **Untuned 1.5B (`results/base_1.5b`): 652/1,034 = 63.1%** (easy 81.8 / medium 66.1 /
    hard 44.8 / extra 45.8), mean 4.42 s/q (3x slower), ~76 min, peak 1.19 GB allocated.
    179 `no_such_column` (133 wrong alias), 189 wrong results. JOIN 47.5%, no JOIN 73.2%.
    Some "wrong" results are Spider gold quirks (e.g. gold uses a column named `average`).
  - Groq baseline: `python -m text2sql.baseline_api` (default `openai/gpt-oss-120b`, run
    `groq_gpt-oss-120b`). Free plan per model: 30 RPM, 1K RPD, 8K TPM, **200K TPD**; cached
    prompt tokens don't count. ~500 dev questions per day, so the run stops and is resumed the
    next day with the same command; it scores once all 1,034 are answered.
  - **Groq gpt-oss-120b (`results/groq_gpt-oss-120b`): 819/1,034 = 79.2%** (easy 91.1 / medium
    80.3 / hard 73.6 / extra 64.5), mean 0.70 s/q over the network, free tier ($0), 468K input +
    163K output tokens, spread over 3 days of free quota. Only 1 execution error (0 `no_such_column`);
    214 wrong results. JOIN 68.6%, no JOIN 86.1%. Versus SFT 1.5B: Groq right / ours wrong 151,
    ours right / Groq wrong 91. Many of Groq's misses are style differences from Spider gold
    (adds DISTINCT, CASTs text numbers, NOT EXISTS over both friend columns, extra columns): the
    fine-tuned model has learned Spider's conventions, which is part of its gain.
- **Phase 3: QLoRA SFT.** `python -m text2sql.train_sft --config <yaml> [--dry-run]`. Targets are
  gold SQL through `prompts.normalize_sql` (whitespace only, verified to give identical results on
  all 9,693 train+dev queries); loss on the SQL only; 8,574 of 8,659 train examples kept at 2048
  tokens (82 too long, 3 broken gold). `padding_free: false` (batch 1 has no padding).
  - **SFT 0.5B (`results/sft_0.5b_colab`, trained on Colab T4, 1 epoch, 536 steps, 23.6 min):
    603/1,034 = 58.3%** (easy 79.4 / medium 58.5 / hard 51.7 / extra 33.1), mean 1.58 s/q.
    +14.2 points over the untuned 0.5B (215 fixed, 68 broken); 4.8 below the untuned 1.5B but
    2.8x faster, and better on hard (51.7 vs 44.8). Still 204 `no_such_column` (131 wrong alias).
    Eval loss flattens after ~step 300 (0.31 -> 0.30) while train loss keeps falling (0.40 -> 0.10).
  - **SFT 1.5B (`results/sft_1.5b_colab`, Colab T4, 1 epoch, 531 steps, 40.0 min, max_seq 1536,
    8,492 examples kept): 759/1,034 = 73.4%** (easy 87.1 / medium 77.8 / hard 57.5 / extra 57.8),
    mean 4.64 s/q locally. +10.3 points over the untuned 1.5B (150 fixed, 43 broken), +15.1 over
    SFT 0.5B. `no_such_column` down to 75 (51 wrong alias); 190 wrong results. JOIN 59.6%, no JOIN
    82.4%. Eval loss 0.25 (flat from step 200), train loss 0.137. 197 questions all four local runs
    get wrong; at least one run is right on 80.9%.
- **Phase 4: error analysis and improvements.**
  - `python -m text2sql.self_correct --from-run sft_1.5b_colab [--method resample] [--limit 5]`:
    retries only SQL that SQLite refuses to run (85 of 1,034 for SFT 1.5B), up to 3 rounds, same
    model and adapter. `feedback` shows the error plus a schema hint ("T2 is the table ..., the column
    name is in the table singer"); `resample` is the control (same question, sampling, no error).
    Never reads gold before scoring. Accuracy can't drop (failing SQL is already wrong); ceiling
    844/1,034 = 81.6%. Writes `results/<run>_<method>/`; latency includes the retries.
    Empty results are not retried: 44 correct vs 46 wrong, no signal.
  - **Results on SFT 1.5B (73.4% before), one seed each: `resample` 782/1,034 = 75.6%** (23 of 85
    fixed, mean 5.55 s/q, p95 13.6 s), `feedback` 773 = 74.8% (14 fixed, mean 5.87 s/q). The error
    message did not help: with feedback the model repeated its previous SQL in 84 of 191 attempts
    (44%), against 37 of 181 (20%) for resample. It was only trained on single-turn prompts.
    Difference is borderline (10 fixed by both, 4 only feedback, 13 only resample; exact McNemar
    p = 0.049), and feedback's first retry is greedy while resample's is sampled.
  - `python -m text2sql.error_analysis --run <run> [--compare <run>]` (CPU, seconds): types of wrong
    answers in `results/<run>/error_analysis.{json,md}`. SFT 1.5B, 275 wrong: 85 SQL errors,
    51 wrong tables, 33 structure, 30 filter, 22 output columns, 22 value case ('Cat' vs 'cat'),
    12 DISTINCT. world_1 (61) and car_1 (49) are 40% of all errors.
  - `python -m text2sql.value_fix --from-run <run>` (CPU, 0.7 ms/question, any run): when a filter value
    differs from the database only in upper/lower case and has exactly one spelling there, use that
    spelling. Writes `results/<run>_values/`. Fixed / broken: SFT 1.5B 12 / 0 (74.6%), **SFT 1.5B +
    resample 14 / 0 (796/1,034 = 77.0%, best local result)**, Groq 12 / 0 (831 = 80.4%).
    Always compare like with like: 77.0% goes against Groq's 80.4%, not its raw 79.2%.
  - These steps were chosen by looking at dev errors, so dev could be optimistic for them. The final
    numbers are on the Spider test split (Phase 6).
- **Phase 5: GRPO** with an execution reward, on a Colab T4 (**not locally**). DONE.
  `python -m text2sql.train_grpo --config configs/grpo_1.5b_colab.yaml`
  [`--dry-run` | `--stop-after 50` | `--resume`], notebook `notebooks/colab_train_grpo.ipynb`.
  - Continues the SFT 1.5B LoRA (upload `outputs/sft_1.5b_colab.zip` to Colab; it is not on GitHub).
    200 steps of 8 questions x 8 answers, lr 1e-5, no reference model (beta 0), no vLLM.
  - `reward.py`: 1.0 right result, 0.2 runs, 0.0 error / too slow / cut off; value fix applied first.
    4,466 of the 7,000 train_spider questions are used: no easy ones (1,694), no trivial gold results
    (300: empty or only 0/NULL, rewarded by accident), prompts up to 1,024 tokens (527 longer).
  - Laptop dry run (0.5B, 2 x 4 answers) works in fp16: 0.74 GB allocated, 37 s per step.
  - Checked on CPU with a tiny random model through Unsloth's patched trainer: it learns, and
    stop / resume / final work. `grad_norm: nan` in the first ~3 steps is the fp16 loss scale settling.
  - 1.5B run: 200 steps, 26-29 s per step (~1.6 h), peak 7.45 GB. On sampled training questions, SQL correct
    66.1% -> 78.7% and SQL that runs 86.4% -> 94.2% (first 50 vs last 50 steps).
  - **Results on Spider dev (one seed): no clear gain over SFT.** Fixed / broken and exact McNemar p
    against the same step of SFT 1.5B:
    - model only (`results/grpo_1.5b_colab`): **773/1,034 = 74.8%** vs 73.4% (61 / 47, p = 0.21), 4.63 s/q
    - + value fix, no retries (`..._values`): 783 = 75.7% vs 74.6%, 4.63 s/q
    - + resample (`..._resample`): 780 = 75.4% vs 75.6% (51 / 53, p = 0.92), 5.39 s/q
    - + resample + value fix (`..._resample_values`): 790 = 76.4% vs 77.0% (48 / 54, p = 0.62)
  - GRPO cut SQL errors from 85 to 59, the same errors resample repairs, so the gains overlap: resample
    fixes only 7 of the 59 left (23 of 85 for SFT). Wrong tables went up (51 -> 69), extra-hard went down
    (96 -> 92 correct). Best local result is still SFT 1.5B + resample + value fix, 77.0%.
- **Phase 6: deployment.** Final test, merge LoRA, export GGUF, serve locally, Gradio demo, final README.
  - **Final test, Spider test split (2,147 questions, 40 databases, none of them in train or dev):
    SFT 1.5B + resample + value fix 1,663 = 77.5%** (easy 90.2 / medium 80.2 / hard 70.2 / extra 63.6),
    mean 5.40 s/q, p95 12.6 s (`results/sft_1.5b_test_resample_values`). Step by step: model only
    1,560 = 72.7% (4.41 s/q), + resample 1,626 = 75.7% (66 of 187 failing SQL fixed), + value fix
    38 fixed / 1 broken. Matches dev (73.4 / 75.6 / 77.0), so the dev choices did not overfit.
  - **The test split has been used: do not change the model, prompts or settings because of it.**
    Compare test only with test (Groq has only been run on dev).
  - Pending: untuned 1.5B on test (`--split test --run-name base_1.5b_test`), to show the gain there.

Current status: Phases 0-3 done. Baselines: 0.5B 44.1%, 1.5B 63.1%, Groq gpt-oss-120b 79.2%.
SFT: 0.5B 58.3%, 1.5B 73.4%. Phase 4 done: SFT 1.5B + resample +
value fix 77.0% (Groq + value fix 80.4%). Phase 5 done: GRPO 1.5B 74.8% alone, 76.4% with resample +
value fix, no clear gain over SFT. Final test (Spider test split): SFT 1.5B + resample + value fix 77.5%.
Next: untuned 1.5B on test, then the Gradio demo, GGUF export and README.
