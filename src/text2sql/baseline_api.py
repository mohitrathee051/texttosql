"""Big-model baseline through the Groq API (Phase 2, optional).

Sends every question of a Spider split to a large model served by Groq, with exactly the
prompt the local models get (prompts.build_messages), pulls the SQL out of the reply with
prompts.extract_sql, writes results/<run_name>/predictions.jsonl and scores it like any
other run.

    - Needs GROQ_API_KEY in the project's .env (read from there only, never printed).
      Without it the script says so and exits cleanly.
    - OpenAI Python SDK pointed at Groq's OpenAI-compatible endpoint; temperature 0.
    - gpt-oss models "think" before answering. The thinking comes back separately and its
      tokens count toward --max-tokens and the output tokens. <think> blocks that other
      models put inside the answer are removed before extracting the SQL.
    - Resumable like infer.py: each answer is written as soon as it arrives, and re-running
      the same command continues where it stopped (Ctrl+C is safe).
    - Free-tier rate limits: short waits (per-minute limits) are waited out automatically.
      If Groq asks for a long wait (e.g. the daily token cap), the run stops with its
      progress saved: run the same command again later. Scoring happens once every question
      has an answer.
    - latency_s is the time of the successful request only (network + queue + generation),
      not the rate-limit waits. Tokens are recorded per question; pass --price-in/--price-out
      (USD per million tokens, from groq.com/pricing) to also record what it would cost on
      a paid plan. The free tier costs nothing.

CLI:
    python -m text2sql.baseline_api --limit 5                       # quick test
    python -m text2sql.baseline_api                                 # all 1,034 dev questions
    python -m text2sql.baseline_api --model qwen/qwen3.8-27b --run-name groq_qwen3.8-27b
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import sys
import time
from datetime import datetime, timezone

from tqdm import tqdm

from text2sql.db_utils import ROOT, db_path, get_schema_ddl
from text2sql.evaluate import RESULTS_DIR, SPLITS, compute_metrics, evaluate, load_predictions, load_split, \
    print_summary, write_outputs
from text2sql.prompts import PROMPT_VERSION, build_messages, extract_sql

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "openai/gpt-oss-120b"
DEFAULT_MAX_TOKENS = 1024     # room for the model's thinking plus the SQL
MAX_WAIT_S = 120              # wait out rate limits up to this long; longer means "come back later"
MAX_ATTEMPTS = 8
_THINK = re.compile(r"<think>.*?(?:</think>|$)", flags=re.S | re.I)


class StopRun(Exception):
    """Stop cleanly; predictions written so far are kept."""


def _retry_after(err) -> float | None:
    """Seconds Groq asks us to wait (retry-after header), if it says."""
    try:
        value = err.response.headers.get("retry-after")
        return float(value) if value is not None else None
    except (AttributeError, TypeError, ValueError):
        return None


def _human(seconds: float) -> str:
    minutes = round(seconds / 60)
    return f"{minutes // 60} h {minutes % 60} min" if minutes >= 60 else f"{max(minutes, 1)} min"


def ask(client, model: str, messages: list[dict], max_tokens: int, reasoning_effort: str | None,
        limits: dict) -> tuple[object, float]:
    """One chat completion with retries. Returns (response, latency of the successful attempt)."""
    import openai

    extra = {"reasoning_effort": reasoning_effort} if reasoning_effort else {}
    for attempt in range(MAX_ATTEMPTS):
        start = time.perf_counter()
        try:
            raw = client.chat.completions.with_raw_response.create(
                model=model, messages=messages, temperature=0, max_tokens=max_tokens, **extra)
            latency = time.perf_counter() - start
            if not limits:  # Groq: limit-requests is per day, limit-tokens is per minute
                limits.update({k: raw.headers.get(f"x-ratelimit-{k}")
                               for k in ("limit-requests", "limit-tokens")})
            return raw.parse(), latency
        except openai.RateLimitError as err:
            wait = _retry_after(err)
            if wait is None:
                wait = min(60.0, 2.0 ** attempt)
            if wait > MAX_WAIT_S:
                raise StopRun(f"Groq rate limit (probably the daily cap): it asks to wait about {_human(wait)}.")
            tqdm.write(f"rate limited, waiting {wait:.0f} s")
            time.sleep(wait + 0.5)
        except (openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError) as err:
            if attempt >= 4:
                raise StopRun(f"Groq unreachable after several tries ({err.__class__.__name__}).")
            tqdm.write(f"{err.__class__.__name__}, retrying")
            time.sleep(min(60.0, 2.0 ** (attempt + 1)))
    raise StopRun("Groq kept rate-limiting this request.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=DEFAULT_MODEL, help="Groq model id (default: %(default)s)")
    p.add_argument("--run-name", help="results/<run-name>/ (default: groq_<model name>)")
    p.add_argument("--split", choices=sorted(SPLITS), default="dev")
    p.add_argument("--limit", type=int, help="only the first N examples (quick test)")
    p.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    p.add_argument("--reasoning-effort", choices=["low", "medium", "high"],
                   help="gpt-oss thinking budget (default: Groq's own default)")
    p.add_argument("--price-in", type=float, help="USD per million input tokens, to record cost")
    p.add_argument("--price-out", type=float, help="USD per million output tokens, to record cost")
    p.add_argument("--out-dir", type=lambda s: ROOT / s, default=RESULTS_DIR)
    p.add_argument("--overwrite", action="store_true", help="discard existing predictions for this run")
    p.add_argument("--no-eval", action="store_true", help="only generate, don't run the checker")
    args = p.parse_args()

    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")  # into this process only
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        print("GROQ_API_KEY is not set in .env, so the Groq baseline is skipped.")
        return

    import openai
    from openai import OpenAI

    run_name = args.run_name or "groq_" + args.model.split("/")[-1]
    examples = load_split(args.split)
    ids = list(range(len(examples)))[: args.limit] if args.limit else list(range(len(examples)))
    out_dir = args.out_dir / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path, config_path = out_dir / "predictions.jsonl", out_dir / "run_config.json"

    config = {"provider": "groq", "base_url": GROQ_BASE_URL, "model": args.model, "split": args.split,
              "prompt_version": PROMPT_VERSION, "max_tokens": args.max_tokens,
              "reasoning_effort": args.reasoning_effort, "temperature": 0,
              "price_in_usd_per_m": args.price_in, "price_out_usd_per_m": args.price_out}

    done: set[int] = set()
    previous_seconds = 0.0
    if pred_path.exists() and not args.overwrite:
        old = json.loads(config_path.read_text()) if config_path.exists() else {}
        same = all(old.get(k) == config[k] for k in ("model", "split", "prompt_version", "max_tokens",
                                                      "reasoning_effort"))
        if not same:
            sys.exit(f"{pred_path} exists from a different setup. Use another --run-name, or --overwrite.")
        done = set(load_predictions(pred_path, examples))
        config = {**old, **config}
        previous_seconds = old.get("request_seconds_total", 0.0)
    elif pred_path.exists():
        pred_path.unlink()
    todo = [i for i in ids if i not in done]
    print(f"{len(ids)} examples: {len(done & set(ids))} already done, {len(todo)} to ask -> {pred_path}")
    config_path.write_text(json.dumps(config, indent=2) + "\n")

    client = OpenAI(api_key=api_key, base_url=GROQ_BASE_URL, max_retries=0, timeout=120)
    test_db = SPLITS[args.split][1]
    schemas: dict[str, str] = {}
    limits: dict = {}
    seconds, stopped = 0.0, None
    try:
        with open(pred_path, "a") as f:
            for i in tqdm(todo, desc="asking groq", unit="q"):
                ex = examples[i]
                if ex["db_id"] not in schemas:
                    schemas[ex["db_id"]] = get_schema_ddl(db_path(ex["db_id"], test=test_db))
                resp, latency = ask(client, args.model, build_messages(schemas[ex["db_id"]], ex["question"]),
                                    args.max_tokens, args.reasoning_effort, limits)
                if len(limits) and not config.get("rate_limits"):
                    config["rate_limits"] = limits
                    tqdm.write(f"Groq limits for this key: {limits.get('limit-requests')} requests/day, "
                               f"{limits.get('limit-tokens')} tokens/minute")
                choice = resp.choices[0]
                content = choice.message.content or ""
                usage = resp.usage
                details = getattr(usage, "completion_tokens_details", None) if usage else None
                record = {"id": i, "db_id": ex["db_id"], "question": ex["question"],
                          "pred_sql": extract_sql(_THINK.sub("", content)), "raw_output": content,
                          "finish_reason": choice.finish_reason, "latency_s": round(latency, 4),
                          "input_tokens": getattr(usage, "prompt_tokens", None),
                          "output_tokens": getattr(usage, "completion_tokens", None),
                          "reasoning_tokens": getattr(details, "reasoning_tokens", None)}
                if args.price_in is not None and args.price_out is not None and usage:
                    record["cost_usd"] = round((usage.prompt_tokens * args.price_in
                                                + usage.completion_tokens * args.price_out) / 1e6, 8)
                seconds += latency
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
    except openai.AuthenticationError:
        sys.exit("Groq rejected the key (401). It may be revoked or mistyped: check GROQ_API_KEY in .env.")
    except openai.NotFoundError:
        sys.exit(f"Model '{args.model}' was not found on Groq. See: python scripts/test_groq.py --list-models")
    except openai.BadRequestError as err:
        sys.exit(f"Groq refused the request (400): {err.message}")
    except StopRun as err:
        stopped = str(err)
    except KeyboardInterrupt:
        stopped = "Stopped with Ctrl+C."

    config.update({"finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "python": platform.python_version(), "n_examples": len(ids),
                   "request_seconds_total": round(previous_seconds + seconds, 1)})
    config_path.write_text(json.dumps(config, indent=2) + "\n")

    preds = load_predictions(pred_path, examples)
    preds = {i: preds[i] for i in ids if i in preds}
    if stopped or len(preds) < len(ids):
        print(f"\n{stopped or ''}\n{len(preds)} of {len(ids)} answered and saved. "
              "Run the same command again later to continue; scoring runs once all are done.")
        sys.exit(1 if stopped else 0)
    if args.no_eval:
        return
    records = evaluate(examples, preds, split=args.split)
    metrics = compute_metrics(records, run_name=run_name, split=args.split, n_split=len(examples),
                              settings=config)
    write_outputs(records, metrics, out_dir)
    print_summary(metrics, out_dir)


if __name__ == "__main__":
    main()
