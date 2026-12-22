"""Local inference: generate SQL for a Spider split with a base or fine-tuned model.

Turns (model, split) into results/<run_name>/predictions.jsonl in the format evaluate.py
scores, then runs the evaluation (unless --no-eval). Used for the untuned baselines
(Phase 2) and later for fine-tuned adapters (Phase 3+).

    - Loads the model in 4-bit with fp16 compute via Unsloth (never bf16: Turing GPU),
      optionally with a LoRA adapter.
    - Prompts come from prompts.py (identical for every model); SQL is pulled out of the
      response with prompts.extract_sql.
    - Pure greedy decoding: do_sample=False and repetition_penalty=1.0, overriding the
      model's generation_config (which ships temperature 0.7 and repetition_penalty 1.05).
      Same question -> same answer, and repeated identifiers (T1., table names) aren't penalised.
    - Batch size 1, so latency_s is the honest per-question latency a single user would see.
    - Each prediction is written as soon as it's generated; re-running the same command
      resumes where it stopped (Ctrl+C is safe). --overwrite starts over.

CLI:
    python -m text2sql.infer --model models/qwen2.5-coder-0.5b-instruct-4bit --run-name base_0.5b
    python -m text2sql.infer --model unsloth/Qwen2.5-Coder-1.5B-Instruct --run-name base_1.5b --limit 50
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from tqdm import tqdm

from text2sql.db_utils import ROOT, db_path, get_schema_ddl
from text2sql.evaluate import RESULTS_DIR, SPLITS, compute_metrics, evaluate, load_predictions, load_split, \
    print_summary, write_outputs
from text2sql.prompts import PROMPT_VERSION, build_messages, extract_sql

DEFAULT_MAX_NEW_TOKENS = 256
DEFAULT_MAX_SEQ_LENGTH = 2048


def resolve_model(name: str) -> str:
    """Absolute path for a local model folder (relative to the project root), else a Hub id unchanged."""
    local = Path(name) if Path(name).is_absolute() else ROOT / name
    if local.is_dir():
        return str(local)
    if name.startswith((".", "/", "models/", "outputs/")):
        sys.exit(f"Local model folder not found: {local}")
    return name


def load_model(model_name: str, adapter: str | None, max_seq_length: int):
    import unsloth  # noqa: F401  (must be imported before transformers / peft)
    import torch
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=resolve_model(model_name),
        max_seq_length=max_seq_length,
        dtype=torch.float16,  # explicit fp16: GTX 1650 (Turing) has no bf16
        load_in_4bit=True,
    )
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, resolve_model(adapter))
    FastLanguageModel.for_inference(model)
    # generation_config ships max_length=32768; we always pass max_new_tokens, and having both
    # set makes transformers warn on every single generate() call.
    model.generation_config.max_length = None
    return model, tokenizer


def generate_one(model, tokenizer, messages: list[dict], max_new_tokens: int,
                 temperature: float = 0.0, seed: int = 0) -> dict:
    """One response. Greedy by default; temperature > 0 samples (used by self_correct.py)."""
    import torch

    if temperature > 0:
        # Explicit values: a None here would be filled from the model's generation_config (top_k 20, top_p 0.8).
        decoding = {"do_sample": True, "temperature": temperature, "top_p": 0.95, "top_k": 0}
        torch.manual_seed(seed)
    else:
        decoding = {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}

    start = time.perf_counter()
    enc = tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                        return_tensors="pt", return_dict=True)
    input_ids = enc["input_ids"].to("cuda")
    attention_mask = enc["attention_mask"].to("cuda")
    with torch.inference_mode():
        out = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            **decoding,
            repetition_penalty=1.0,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    new_tokens = out[0, input_ids.shape[1]:]
    raw = tokenizer.decode(new_tokens, skip_special_tokens=True)
    torch.cuda.synchronize()
    return {"raw_output": raw, "latency_s": round(time.perf_counter() - start, 4),
            "input_tokens": int(input_ids.shape[1]), "output_tokens": int(len(new_tokens))}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="local model folder or Hub id")
    p.add_argument("--adapter", help="LoRA adapter folder (fine-tuned runs)")
    p.add_argument("--run-name", required=True, help="results/<run-name>/ gets predictions + metrics")
    p.add_argument("--split", choices=sorted(SPLITS), default="dev")
    p.add_argument("--limit", type=int, help="only the first N examples (quick test)")
    p.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    p.add_argument("--max-seq-length", type=int, default=DEFAULT_MAX_SEQ_LENGTH)
    p.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    p.add_argument("--overwrite", action="store_true", help="discard existing predictions for this run")
    p.add_argument("--no-eval", action="store_true", help="only generate, don't run the checker")
    args = p.parse_args()

    examples = load_split(args.split)
    ids = list(range(len(examples)))[: args.limit] if args.limit else list(range(len(examples)))
    out_dir = args.out_dir / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path, config_path = out_dir / "predictions.jsonl", out_dir / "run_config.json"

    config = {"model": args.model, "adapter": args.adapter, "split": args.split,
              "prompt_version": PROMPT_VERSION, "max_new_tokens": args.max_new_tokens,
              "max_seq_length": args.max_seq_length, "decoding": "greedy, repetition_penalty=1.0",
              "batch_size": 1, "load_in_4bit": True, "dtype": "float16"}

    # Resume: keep predictions already written by an identical earlier run.
    done: set[int] = set()
    previous_seconds = 0.0
    if pred_path.exists() and not args.overwrite:
        old = json.loads(config_path.read_text()) if config_path.exists() else {}
        same = all(old.get(k) == config[k] for k in ("model", "adapter", "split", "prompt_version",
                                                      "max_new_tokens"))
        if not same:
            sys.exit(f"{pred_path} exists from a different setup. Use another --run-name, or --overwrite.")
        done = set(load_predictions(pred_path, examples))
        config = {**old, **config}  # keep gpu / vram info from the earlier session
        previous_seconds = old.get("generation_seconds_total", 0.0)
    elif pred_path.exists():
        pred_path.unlink()
    todo = [i for i in ids if i not in done]
    print(f"{len(ids)} examples: {len(done & set(ids))} already done, {len(todo)} to generate -> {pred_path}")
    # Written before generating (and again at the end) so an interrupted run can be resumed.
    config_path.write_text(json.dumps(config, indent=2) + "\n")

    peak_vram_gb, gen_seconds = None, 0.0
    if todo:
        import torch

        model, tokenizer = load_model(args.model, args.adapter, args.max_seq_length)
        torch.cuda.reset_peak_memory_stats()
        test_db = SPLITS[args.split][1]
        schemas: dict[str, str] = {}
        with open(pred_path, "a") as f:
            for i in tqdm(todo, desc="generating", unit="q"):
                ex = examples[i]
                if ex["db_id"] not in schemas:
                    schemas[ex["db_id"]] = get_schema_ddl(db_path(ex["db_id"], test=test_db))
                gen = generate_one(model, tokenizer, build_messages(schemas[ex["db_id"]], ex["question"]),
                                   args.max_new_tokens)
                gen_seconds += gen["latency_s"]
                record = {"id": i, "db_id": ex["db_id"], "question": ex["question"],
                          "pred_sql": extract_sql(gen["raw_output"]), **gen}
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
        peak_vram_gb = round(torch.cuda.max_memory_allocated() / 1024**3, 3)
        config.update({"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
                       "peak_vram_allocated_gb": peak_vram_gb})

    config.update({"finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "python": platform.python_version(), "n_examples": len(ids),
                   "generation_seconds_total": round(previous_seconds + gen_seconds, 1)})
    config_path.write_text(json.dumps(config, indent=2) + "\n")

    if args.no_eval:
        return
    preds = load_predictions(pred_path, examples)
    preds = {i: preds[i] for i in ids if i in preds}
    records = evaluate(examples, preds, split=args.split)
    metrics = compute_metrics(records, run_name=args.run_name, split=args.split, n_split=len(examples),
                              settings=config)
    write_outputs(records, metrics, out_dir)
    print_summary(metrics, out_dir)


if __name__ == "__main__":
    main()
