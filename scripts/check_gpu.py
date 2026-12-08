"""GPU + Unsloth smoke test for a 4 GB Turing card (GTX 1650, sm_75).

What it checks, in order:
  1. torch sees the GPU; prints name, compute capability, total/free VRAM.
  2. fp16 matmul works and native bf16 is NOT available (Turing has no bf16
     hardware: torch may still report emulated support, so we force fp16).
  3. A tiny Triton kernel compiles and runs (Unsloth's kernels are Triton).
  4. Loads Qwen2.5-Coder-0.5B-Instruct in 4-bit (QLoRA-style NF4) via Unsloth,
     generates one SQL query for a toy schema, and executes it on an
     in-memory SQLite DB built from that schema.
  5. Prints peak VRAM (torch allocator peak + whole-device usage).

Usage:
    python scripts/check_gpu.py                       # local models/qwen2.5-coder-0.5b-instruct-4bit
    python scripts/check_gpu.py --model unsloth/Qwen2.5-Coder-1.5B-Instruct   # from the Hub
"""

from __future__ import annotations

import argparse
import re
import sqlite3
import sys
import time
from pathlib import Path

import unsloth  # noqa: F401  (must be imported before transformers/peft/trl)
import torch

ROOT = Path(__file__).resolve().parents[1]
LOCAL_MODEL = Path("models/qwen2.5-coder-0.5b-instruct-4bit")  # relative to ROOT

TOY_SCHEMA = """\
CREATE TABLE department (
    dept_id INTEGER PRIMARY KEY,
    name    TEXT NOT NULL,
    budget  REAL
);
CREATE TABLE employee (
    emp_id    INTEGER PRIMARY KEY,
    name      TEXT NOT NULL,
    salary    REAL,
    hire_year INTEGER,
    dept_id   INTEGER REFERENCES department(dept_id)
);"""

TOY_ROWS = """\
INSERT INTO department VALUES (1,'Engineering',500000),(2,'Sales',200000),(3,'HR',90000);
INSERT INTO employee VALUES
  (1,'Asha',120000,2019,1),(2,'Ben',95000,2021,1),(3,'Chen',70000,2020,2),
  (4,'Dana',65000,2022,2),(5,'Eli',60000,2018,3);"""

QUESTION = "What is the average salary of employees in each department? Show the department name and the average salary."

GB = 1024**3


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def check_torch() -> None:
    section("PyTorch / CUDA")
    print(f"torch {torch.__version__} | built for CUDA {torch.version.cuda}")
    if not torch.cuda.is_available():
        sys.exit("FAIL: torch.cuda.is_available() is False")
    props = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info()
    print(f"device: {props.name} | compute capability {props.major}.{props.minor}")
    print(f"VRAM total: {total / GB:.2f} GB | free now: {free / GB:.2f} GB")
    arch = f"sm_{props.major}{props.minor}"
    if arch not in torch.cuda.get_arch_list():
        sys.exit(f"FAIL: this torch build has no kernels for {arch}: {torch.cuda.get_arch_list()}")

    x = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
    torch.cuda.synchronize()
    print(f"fp16 matmul ok: {tuple((x @ x).shape)}")
    native_bf16 = props.major >= 8
    print(f"native bf16: {native_bf16} (torch.cuda.is_bf16_supported() -> {torch.cuda.is_bf16_supported()}, "
          "may be emulated) => use fp16")
    del x


def check_triton() -> None:
    section("Triton")
    import triton
    import triton.language as tl

    @triton.jit
    def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=mask) + tl.load(y_ptr + offs, mask=mask), mask=mask)

    n = 4096
    a = torch.randn(n, device="cuda", dtype=torch.float16)
    b = torch.randn(n, device="cuda", dtype=torch.float16)
    out = torch.empty_like(a)
    add_kernel[(triton.cdiv(n, 1024),)](a, b, out, n, BLOCK=1024)
    torch.cuda.synchronize()
    ok = torch.allclose(out, a + b)
    print(f"triton {triton.__version__} fp16 kernel ok: {ok}")
    if not ok:
        sys.exit("FAIL: Triton kernel produced wrong results")


def extract_sql(text: str) -> str:
    """Pull SQL out of a ```sql fenced block if present, else return the raw text."""
    m = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.S | re.I)
    return (m.group(1) if m else text).strip()


def check_unsloth(model_name: str, max_seq_length: int) -> None:
    from unsloth import FastLanguageModel

    section(f"Unsloth 4-bit load: {model_name}")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_length,
        dtype=torch.float16,  # never bf16 on Turing
        load_in_4bit=True,
    )
    FastLanguageModel.for_inference(model)
    print(f"loaded in {time.perf_counter() - t0:.1f}s | "
          f"VRAM allocated after load: {torch.cuda.memory_allocated() / GB:.3f} GB")

    messages = [
        {"role": "system", "content": "You are an expert SQLite assistant. Given a database schema and a question, "
                                      "reply with a single SQLite query and nothing else."},
        {"role": "user", "content": f"Schema:\n{TOY_SCHEMA}\n\nQuestion: {QUESTION}"},
    ]
    input_ids = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    )["input_ids"].to("cuda")

    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(input_ids=input_ids, max_new_tokens=128, do_sample=False,
                             pad_token_id=tokenizer.eos_token_id)
    torch.cuda.synchronize()
    gen_s = time.perf_counter() - t0
    new_tokens = out[0, input_ids.shape[1]:]
    raw = tokenizer.decode(new_tokens, skip_special_tokens=True)
    sql = extract_sql(raw)

    section("Generation")
    print(f"question: {QUESTION}")
    print(f"prompt tokens: {input_ids.shape[1]} | new tokens: {len(new_tokens)} | "
          f"{gen_s:.2f}s ({len(new_tokens) / gen_s:.1f} tok/s)")
    print(f"generated SQL:\n{sql}")

    section("Execute on toy SQLite DB")
    con = sqlite3.connect(":memory:")
    con.executescript(TOY_SCHEMA + "\n" + TOY_ROWS)
    try:
        rows = con.execute(sql).fetchall()
        print(f"executed ok -> {rows}")
    except sqlite3.Error as e:
        print(f"SQL did not execute ({type(e).__name__}: {e}). Smoke test still passes: "
              "this only checks that the pipeline runs, not that the model is correct.")
    finally:
        con.close()

    section("Peak VRAM")
    peak_alloc = torch.cuda.max_memory_allocated() / GB
    peak_reserved = torch.cuda.max_memory_reserved() / GB
    free, total = torch.cuda.mem_get_info()
    print(f"torch peak allocated: {peak_alloc:.3f} GB")
    print(f"torch peak reserved:  {peak_reserved:.3f} GB")
    print(f"device in use now (incl. CUDA context, other procs): {(total - free) / GB:.3f} / {total / GB:.2f} GB")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=str(LOCAL_MODEL),
                   help="local model folder or Hub id (default: %(default)s)")
    p.add_argument("--max-seq-length", type=int, default=2048)
    p.add_argument("--skip-model", action="store_true", help="only run torch/Triton checks")
    args = p.parse_args()

    model = args.model
    local = Path(model) if Path(model).is_absolute() else ROOT / model
    if local.is_dir():
        model = str(local)  # load from disk, no Hub download
    elif model.startswith((".", "/", "models/")):
        sys.exit(f"FAIL: local model folder not found: {local}")

    check_torch()
    check_triton()
    if not args.skip_model:
        check_unsloth(model, args.max_seq_length)
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
