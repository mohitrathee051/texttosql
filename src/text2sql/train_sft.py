"""QLoRA supervised fine-tuning on Spider train with Unsloth + TRL (Phase 3).

Fine-tunes Qwen2.5-Coder in 4-bit with LoRA adapters on a 4 GB GTX 1650 and saves the
adapter to outputs/<run_name>/final/. Score it afterwards with infer.py --adapter.

    - Training examples are built with prompts.build_messages, so the model is trained on
      exactly the prompt it sees at inference. The target is the gold SQL tidied by
      prompts.normalize_sql (whitespace only; it gives identical results on every Spider query).
    - Loss on the SQL answer only: the prompt tokens get label -100.
    - Examples longer than max_seq_length are dropped, never truncated (truncating would cut
      the SQL). Gold queries that fail to run (3 in Spider train) are dropped too.
    - fp16 only, never bf16 (Turing); 4-bit NF4, batch 1 + gradient accumulation, Unsloth
      gradient checkpointing, adamw_8bit. Everything else comes from the YAML config.
    - A random slice of Spider dev (data.eval_subset) gives an eval loss during training,
      for monitoring only: no checkpoint is picked by it.
    - W&B logging only if WANDB_API_KEY is in .env; otherwise the loss is printed and saved
      locally (results/<run_name>/train_log.json).

Dry run (--dry-run): a few optimizer steps (--dry-run-steps, default 5) on the longest
examples (the worst case for VRAM), one eval and one save, into outputs/<run_name>_dryrun/.
Prints peak VRAM, the speed after the first (warm-up) step, and a rough estimate of the
full run's duration. Do it before every full run.

CLI:
    python -m text2sql.train_sft --config configs/sft_0.5b.yaml --dry-run
    python -m text2sql.train_sft --config configs/sft_0.5b.yaml
    python -m text2sql.train_sft --config configs/sft_0.5b.yaml --resume     # after Ctrl+C
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml
from tqdm import tqdm

from text2sql.db_utils import ROOT, db_path, execute, get_schema_ddl
from text2sql.evaluate import RESULTS_DIR
from text2sql.infer import resolve_model
from text2sql.prompts import PROMPT_VERSION, build_messages, normalize_sql

DEFAULT_DRY_RUN_STEPS = 5
DRY_RUN_EVAL_EXAMPLES = 20
OUTPUTS_DIR = ROOT / "outputs"


def load_config(path: Path) -> dict:
    path = path if path.is_absolute() or path.exists() else ROOT / path
    if not path.is_file():
        sys.exit(f"Config not found: {path}")
    cfg = yaml.safe_load(path.read_text())
    m, data, t = cfg["model"], cfg["data"], cfg["training"]
    if m.get("dtype") != "float16" or t.get("bf16") or not t.get("fp16"):
        sys.exit("The GTX 1650 has no bf16: the config needs model.dtype float16, fp16: true, bf16: false.")
    if not m.get("load_in_4bit"):
        sys.exit("Only 4-bit QLoRA fits in 4 GB: set model.load_in_4bit: true.")
    if data.get("schema_format") != "ddl":
        sys.exit(f"schema_format {data.get('schema_format')!r} is not implemented yet (only 'ddl').")
    if not data.get("drop_overlong"):
        sys.exit("drop_overlong must be true: truncating an example would cut its SQL answer.")
    return cfg


def tokenize_example(tokenizer, schema: str, question: str, sql: str,
                     completion_only: bool) -> tuple[list[int], list[int]]:
    """input_ids for prompt + answer, and labels with the prompt masked out (-100)."""
    prompt = tokenizer.apply_chat_template(build_messages(schema, question), add_generation_prompt=True,
                                           tokenize=True, return_dict=True)["input_ids"]
    full = tokenizer.apply_chat_template(build_messages(schema, question, sql),
                                         tokenize=True, return_dict=True)["input_ids"]
    if full[:len(prompt)] != prompt:
        raise ValueError("Chat template: the prompt is not a prefix of prompt + answer.")
    labels = [-100] * len(prompt) + full[len(prompt):] if completion_only else list(full)
    return full, labels


def build_rows(examples: list[dict], tokenizer, spider_dir: Path, max_seq_length: int,
               completion_only: bool, desc: str) -> tuple[list[dict], dict]:
    """Tokenized training rows, plus counts of what was kept and dropped."""
    rows, schemas = [], {}
    stats = {"total": len(examples), "dropped_gold_fails": 0, "dropped_overlong": 0}
    for ex in tqdm(examples, desc=f"preparing {desc}", unit="ex"):
        path = db_path(ex["db_id"], spider_dir)
        if not execute(path, ex["query"]).ok:
            stats["dropped_gold_fails"] += 1
            continue
        if ex["db_id"] not in schemas:
            schemas[ex["db_id"]] = get_schema_ddl(path)
        ids, labels = tokenize_example(tokenizer, schemas[ex["db_id"]], ex["question"],
                                       normalize_sql(ex["query"]), completion_only)
        if len(ids) > max_seq_length:
            stats["dropped_overlong"] += 1
            continue
        rows.append({"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels})
    stats["kept"] = len(rows)
    stats["tokens"] = sum(len(r["input_ids"]) for r in rows)
    stats["answer_tokens"] = sum(sum(x != -100 for x in r["labels"]) for r in rows)
    stats["max_tokens"] = max((len(r["input_ids"]) for r in rows), default=0)
    return rows, stats


def prepare_output_dir(out_dir: Path, *, dry_run: bool, resume: bool, overwrite: bool) -> None:
    if OUTPUTS_DIR not in out_dir.resolve().parents:
        sys.exit(f"output_dir must be inside {OUTPUTS_DIR}, got {out_dir}")
    has_run = out_dir.exists() and any(out_dir.iterdir())
    if dry_run or overwrite:
        if has_run:
            shutil.rmtree(out_dir)
    elif resume:
        if not list(out_dir.glob("checkpoint-*")):
            sys.exit(f"Nothing to resume: no checkpoint-* folder in {out_dir}.")
        if (out_dir / "final").exists():
            sys.exit(f"{out_dir} already has a finished run (final/). Use --overwrite to train again.")
    elif has_run:
        sys.exit(f"{out_dir} already has a run. Use --resume to continue it, or --overwrite to start over.")
    out_dir.mkdir(parents=True, exist_ok=True)


def wandb_setting(cfg: dict, *, dry_run: bool, no_wandb: bool) -> str:
    """'wandb' if asked for and possible, else 'none'. The key itself is never printed."""
    wanted = cfg["training"].get("report_to", "none")
    if wanted != "wandb":
        return wanted
    if dry_run or no_wandb:
        return "none"
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")  # into this process only
    if not os.environ.get("WANDB_API_KEY"):
        print("WANDB_API_KEY is not set in .env: no W&B logging (the loss is still printed and saved).")
        return "none"
    w = cfg.get("wandb", {})
    os.environ.setdefault("WANDB_PROJECT", w.get("project", "text2sql"))
    if w.get("tags"):
        os.environ.setdefault("WANDB_TAGS", ",".join(map(str, w["tags"])))
    return "wandb"


def steady_tokens_per_s(log_history: list[dict]) -> float | None:
    """Training speed between the first and the last logged step, so warm-up and compilation
    in step 1 don't count. None if fewer than two step logs carry token counts."""
    steps = [h for h in log_history if "loss" in h and "num_input_tokens_seen" in h and "train_runtime" in h]
    if len(steps) < 2:
        return None
    first, last = steps[0], steps[-1]
    seconds = float(last["train_runtime"]) - float(first["train_runtime"])
    tokens = float(last["num_input_tokens_seen"]) - float(first["num_input_tokens_seen"])
    return tokens / seconds if seconds > 0 else None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True, help="e.g. configs/sft_0.5b.yaml")
    p.add_argument("--dry-run", action="store_true",
                   help="a few steps on the longest examples: check VRAM and speed")
    p.add_argument("--dry-run-steps", type=int, default=DEFAULT_DRY_RUN_STEPS,
                   help=f"optimizer steps in a dry run (default {DEFAULT_DRY_RUN_STEPS})")
    p.add_argument("--resume", action="store_true", help="continue from the latest checkpoint")
    p.add_argument("--overwrite", action="store_true", help="delete this run's outputs and start over")
    p.add_argument("--no-wandb", action="store_true", help="don't log to W&B even if a key is set")
    args = p.parse_args()

    cfg = load_config(args.config)
    m, l, data, t = cfg["model"], cfg["lora"], cfg["data"], dict(cfg["training"])
    seed = cfg.get("seed", 3407)
    run_name = cfg["run_name"] + ("_dryrun" if args.dry_run else "")
    out_dir = ROOT / t.pop("output_dir")
    if args.dry_run:
        out_dir = out_dir.with_name(out_dir.name + "_dryrun")
    prepare_output_dir(out_dir, dry_run=args.dry_run, resume=args.resume, overwrite=args.overwrite)
    t["report_to"] = wandb_setting(cfg, dry_run=args.dry_run, no_wandb=args.no_wandb)

    import unsloth  # noqa: F401  (must be imported before transformers / trl / peft)
    import torch
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel

    if not torch.cuda.is_available():
        sys.exit("No CUDA GPU found.")
    max_len = m["max_seq_length"]
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=resolve_model(m["name"]),
        max_seq_length=max_len,
        dtype=torch.float16,  # explicit fp16: GTX 1650 (Turing) has no bf16
        load_in_4bit=True,
    )

    # --- data ---
    spider_dir = ROOT / data["spider_dir"]
    completion_only = data.get("train_on_completions_only", True)
    train_examples = [ex for name in data["train_files"] for ex in json.loads((spider_dir / name).read_text())]
    dev = json.loads((spider_dir / data["eval_file"]).read_text())
    n_eval = DRY_RUN_EVAL_EXAMPLES if args.dry_run else data["eval_subset"]
    eval_examples = random.Random(seed).sample(dev, min(n_eval, len(dev)))
    train_rows, train_stats = build_rows(train_examples, tokenizer, spider_dir, max_len, completion_only, "train")
    eval_rows, eval_stats = build_rows(eval_examples, tokenizer, spider_dir, max_len, completion_only, "eval")
    print(f"train: kept {train_stats['kept']:,} of {train_stats['total']:,} "
          f"({train_stats['dropped_overlong']} longer than {max_len} tokens, "
          f"{train_stats['dropped_gold_fails']} with broken gold SQL); "
          f"{train_stats['tokens']:,} tokens, of which {train_stats['answer_tokens']:,} are SQL answers")

    accum = t["gradient_accumulation_steps"] * t["per_device_train_batch_size"]
    if args.dry_run:
        # The longest examples are the worst case for memory: if these fit, every example fits.
        n = args.dry_run_steps
        train_rows = sorted(train_rows, key=lambda r: len(r["input_ids"]), reverse=True)[:n * accum]
        t.update(max_steps=n, eval_steps=n, save_steps=n, save_total_limit=1, logging_steps=1)

    # --- LoRA adapters ---
    model = FastLanguageModel.get_peft_model(
        model,
        r=l["r"],
        lora_alpha=l["alpha"],
        lora_dropout=l["dropout"],
        target_modules=l["target_modules"],
        bias="none",
        use_gradient_checkpointing=l["use_gradient_checkpointing"],
        random_state=seed,
        use_rslora=l.get("use_rslora", False),
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=Dataset.from_list(train_rows),
        eval_dataset=Dataset.from_list(eval_rows),
        args=SFTConfig(
            output_dir=str(out_dir),
            run_name=run_name,
            seed=seed,
            data_seed=seed,
            max_length=max_len,
            prediction_loss_only=True,
            include_num_input_tokens_seen=True,
            logging_first_step=True,
            **t,
        ),
    )

    torch.cuda.reset_peak_memory_stats()
    try:
        result = trainer.train(resume_from_checkpoint=True if args.resume else None)
    except KeyboardInterrupt:
        if args.dry_run:
            sys.exit("\nStopped.")
        sys.exit(f"\nStopped. Continue later from the last saved checkpoint (every {t['save_steps']} steps):\n"
                 f"  python -m text2sql.train_sft --config {args.config} --resume")
    except torch.cuda.OutOfMemoryError:
        sys.exit(f"\nOut of GPU memory. Lower model.max_seq_length in {args.config} (examples longer "
                 "than it are dropped), then run the dry run again.")
    eval_metrics = trainer.evaluate()

    peak_alloc = torch.cuda.max_memory_allocated() / 1024**3
    peak_reserved = torch.cuda.max_memory_reserved() / 1024**3
    gpu_total = torch.cuda.get_device_properties(0).total_memory / 1024**3

    final_dir = out_dir / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    import peft
    import transformers
    import trl

    runtime = result.metrics.get("train_runtime", 0.0)
    tokens_seen = int(trainer.state.num_input_tokens_seen or 0)
    # After --resume the runtime only covers this session, so tokens/s would be wrong.
    tokens_per_s = round(tokens_seen / runtime, 1) if runtime and not args.resume else None
    steady = steady_tokens_per_s(trainer.state.log_history)
    steady = round(steady, 1) if steady else None
    summary = {
        "run_name": run_name,
        "dry_run": args.dry_run,
        "resumed": args.resume,
        "config_file": str(args.config),
        "config": cfg,
        "base_model": m["name"],
        "adapter_dir": str(final_dir.relative_to(ROOT)),
        "prompt_version": PROMPT_VERSION,
        "target_format": "gold SQL through prompts.normalize_sql",
        "data": {"train": train_stats, "eval": eval_stats,
                 "train_rows_used": len(train_rows), "eval_split": data["eval_file"]},
        "global_steps": trainer.state.global_step,
        "epochs": round(trainer.state.epoch or 0, 3),
        "train_loss": round(result.training_loss, 4),
        "final_eval_loss": round(eval_metrics["eval_loss"], 4),
        "train_runtime_s": round(runtime, 1),
        "tokens_seen": tokens_seen,
        "tokens_per_s": tokens_per_s,
        "tokens_per_s_after_step1": steady,
        "peak_vram_allocated_gb": round(peak_alloc, 3),
        "peak_vram_reserved_gb": round(peak_reserved, 3),
        "gpu": torch.cuda.get_device_name(0),
        "gpu_total_gb": round(gpu_total, 2),
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "unsloth": unsloth.__version__, "transformers": transformers.__version__,
                     "trl": trl.__version__, "peft": peft.__version__},
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (final_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if not args.dry_run:
        res_dir = RESULTS_DIR / run_name
        res_dir.mkdir(parents=True, exist_ok=True)
        (res_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        (res_dir / "train_log.json").write_text(json.dumps(trainer.state.log_history, indent=1) + "\n")

    line = "=" * 70
    print(f"\n{line}")
    print(f"Run:          {run_name}" + (f"  (dry run: {args.dry_run_steps} steps on the "
                                         f"{len(train_rows)} longest examples)" if args.dry_run else ""))
    print(f"Steps:        {trainer.state.global_step}   train loss {result.training_loss:.4f}   "
          f"eval loss {eval_metrics['eval_loss']:.4f}")
    speed = f"   {tokens_per_s:,.0f} tokens/s" if tokens_per_s else ""
    if steady:
        speed += f" ({steady:,.0f} tokens/s after the warm-up step)"
    print(f"Time:         {runtime / 60:.1f} min{speed}")
    print(f"Peak VRAM:    {peak_alloc:.2f} GB allocated, {peak_reserved:.2f} GB reserved "
          f"(GPU has {gpu_total:.2f} GB)")
    if peak_reserved > 0.9 * gpu_total:
        print("              WARNING: close to the limit. A lower max_seq_length would be safer.")
    print(f"Adapter:      {final_dir.relative_to(ROOT)}")
    if args.dry_run and (steady or tokens_per_s):
        epochs = t.get("num_train_epochs", 1)
        est_h = train_stats["tokens"] * epochs / (steady or tokens_per_s) / 3600
        print(f"Full run:     {train_stats['kept']:,} examples, ~{est_h:.1f} h estimated "
              "(rough: the dry run used only the longest examples)")
    print(line)


if __name__ == "__main__":
    main()
