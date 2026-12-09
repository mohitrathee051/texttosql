"""Quick manual test: ask a big model on Groq the same question as scripts/test_model.py.

Sends one customers/orders question to Groq (OpenAI-compatible API) with the same system
prompt and schema as test_model.py, so you can compare its SQL and speed with the local
0.5B model. Prints the model, generated SQL, response time and token counts.

The key is read ONLY from the project's .env (GROQ_API_KEY) and is never printed.
If the key is missing, the script says so and exits without error.

Usage:
    python scripts/test_groq.py                       # default model
    python scripts/test_groq.py --model <model-id>    # pick another Groq model
    python scripts/test_groq.py --list-models         # show models your key can use
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path

import openai
from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
# Largest general model on Groq (checked 2026-12-09). Others that work for SQL:
# openai/gpt-oss-20b, qwen/qwen3.8-27b (fastest, same family as our local Qwen).
DEFAULT_MODEL = "openai/gpt-oss-120b"
# gpt-oss "thinks" before answering, and those reasoning tokens count toward the limit
# (~80 tokens even for this easy question), so the cap must leave room for them.
MAX_TOKENS = 1024

# Same prompt, schema and question as scripts/test_model.py, so the outputs are comparable.
SYSTEM_PROMPT = (
    "You are an expert SQLite assistant. Given a database schema and a question, "
    "reply with a single SQLite query and nothing else."
)

SCHEMA = """\
CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY,
    name        TEXT NOT NULL,
    city        TEXT
);
CREATE TABLE orders (
    order_id    INTEGER PRIMARY KEY,
    customer_id INTEGER REFERENCES customers(customer_id),
    order_date  TEXT,
    amount      REAL
);"""

QUESTION = "What is the total order amount for customers from Pune?"


def extract_sql(text: str) -> str:
    m = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.S | re.I)
    return (m.group(1) if m else text).strip()


def list_models(client: OpenAI) -> None:
    ids = sorted(m.id for m in client.models.list().data)
    print("Models available to your key:")
    for model_id in ids:
        print(f"  {model_id}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=DEFAULT_MODEL, help="Groq model id (default: %(default)s)")
    p.add_argument("--list-models", action="store_true", help="print available model ids and exit")
    args = p.parse_args()

    load_dotenv(ROOT / ".env")
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        print("GROQ_API_KEY is not set in .env, so the Groq test is skipped.\n"
              "Add a line  GROQ_API_KEY=gsk_...  to .env (and save the file) to enable it.")
        return

    client = OpenAI(api_key=api_key, base_url=GROQ_BASE_URL)

    try:
        if args.list_models:
            list_models(client)
            return

        t0 = time.perf_counter()
        resp = client.chat.completions.create(
            model=args.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Schema:\n{SCHEMA}\n\nQuestion: {QUESTION}"},
            ],
            temperature=0,  # deterministic, like greedy decoding locally
            max_tokens=MAX_TOKENS,
        )
        latency = time.perf_counter() - t0
    except openai.AuthenticationError:
        sys.exit("Groq rejected the key (401). It may be revoked or mistyped: check GROQ_API_KEY in .env.")
    except openai.NotFoundError:
        print(f"Model '{args.model}' was not found on Groq.")
        list_models(client)
        sys.exit("Re-run with --model <one of the ids above>.")
    except openai.RateLimitError:
        sys.exit("Groq rate limit hit (429). Wait a minute and try again.")
    except openai.APIConnectionError as e:
        sys.exit(f"Could not reach Groq ({e.__class__.__name__}). Check your internet connection.")

    choice = resp.choices[0]
    sql = extract_sql(choice.message.content or "")
    if not sql and choice.finish_reason == "length":
        sys.exit(f"The model used all {MAX_TOKENS} tokens (mostly thinking) before writing SQL. "
                 "Raise MAX_TOKENS in this script.")
    usage = resp.usage
    details = getattr(usage, "completion_tokens_details", None) if usage else None
    reasoning_tokens = getattr(details, "reasoning_tokens", None)

    print("=" * 70)
    print(f"Provider:        Groq ({GROQ_BASE_URL})")
    print(f"Model:           {resp.model}")
    print(f"Question:        {QUESTION}")
    print(f"Generated SQL:\n{sql}")
    print(f"Response time:   {latency:.2f} s (network + generation)")
    if usage:
        thinking = f", of which {reasoning_tokens} thinking" if reasoning_tokens else ""
        print(f"Tokens:          {usage.prompt_tokens} in, {usage.completion_tokens} out{thinking}")
    print("=" * 70)


if __name__ == "__main__":
    main()
