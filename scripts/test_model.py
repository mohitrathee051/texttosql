"""Quick manual test: load a 4-bit model with Unsloth and generate one SQL query.

Loads the model (fp16 compute, 4-bit weights), asks one question about a small
customers/orders schema using the chat template, decodes greedily, and prints the
GPU name, the generated SQL, generation time and peak VRAM.

Usage:
    python scripts/test_model.py                                   # local 0.5B 4-bit model
    python scripts/test_model.py models/<other-model-folder>
    python scripts/test_model.py unsloth/Qwen2.5-Coder-1.5B-Instruct   # Hub id
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import unsloth  # noqa: F401  (must be imported before torch/transformers/peft/trl)
import torch
from unsloth import FastLanguageModel

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = "models/qwen2.5-coder-0.5b-instruct-4bit"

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


def resolve_model(name: str) -> str:
    """Return an absolute path for a local model folder, or the name unchanged for a Hub id."""
    local = Path(name) if Path(name).is_absolute() else ROOT / name
    if local.is_dir():
        return str(local)
    if name.startswith((".", "/", "models/")):
        raise SystemExit(f"Local model folder not found: {local}")
    return name


def extract_sql(text: str) -> str:
    m = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.S | re.I)
    return (m.group(1) if m else text).strip()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", nargs="?", default=DEFAULT_MODEL, help="model folder or Hub id (default: %(default)s)")
    args = p.parse_args()
    model_name = resolve_model(args.model)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=2048,
        dtype=torch.float16,  # explicit fp16: GTX 1650 (Turing) has no bf16
        load_in_4bit=True,
    )
    FastLanguageModel.for_inference(model)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Schema:\n{SCHEMA}\n\nQuestion: {QUESTION}"},
    ]
    input_ids = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    )["input_ids"].to("cuda")

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(
            input_ids=input_ids,
            max_new_tokens=128,
            do_sample=False,  # greedy
            pad_token_id=tokenizer.eos_token_id,
        )
    torch.cuda.synchronize()
    gen_s = time.perf_counter() - t0

    new_tokens = out[0, input_ids.shape[1]:]
    sql = extract_sql(tokenizer.decode(new_tokens, skip_special_tokens=True))
    peak_alloc = torch.cuda.max_memory_allocated() / 1024**3
    peak_reserved = torch.cuda.max_memory_reserved() / 1024**3

    print("\n" + "=" * 70)
    print(f"GPU:             {torch.cuda.get_device_name(0)}")
    print(f"Model:           {args.model}")
    print(f"Question:        {QUESTION}")
    print(f"Generated SQL:\n{sql}")
    print(f"Generation time: {gen_s:.2f} s ({len(new_tokens)} tokens, {len(new_tokens) / gen_s:.1f} tok/s)")
    print(f"Peak VRAM:       {peak_alloc:.3f} GB allocated, {peak_reserved:.3f} GB reserved")
    print("=" * 70)


if __name__ == "__main__":
    main()
