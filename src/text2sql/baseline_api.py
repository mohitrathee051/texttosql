"""Frontier API baseline: run Spider dev through a hosted model (Phase 2).

Job: produce a predictions JSONL in the exact format evaluate.py expects, from an
OpenAI or Anthropic model, using the same prompts as the local models (prompts.py),
and record the cost and latency of every call.

Responsibilities:
    - Load API keys ONLY from the project's .env file (python-dotenv, load_dotenv()
      at startup). Keys must never be exported as system-wide environment variables or
      written to logs, configs or results.
    - Call the provider with temperature 0, a max_tokens cap and retry/backoff on rate
      limits and transient errors.
    - Record per-call wall-clock latency and input/output token counts; convert to cost
      with a per-model price table kept in this module (prices checked at run time and
      noted with a date in the results).
    - Cache responses on disk keyed by (model, prompt hash) so re-running the evaluation
      never pays twice; support --limit N for cheap smoke runs.

CLI (planned):
    python -m text2sql.baseline_api --provider anthropic --model <model-id> --split dev --limit 50
"""
