"""GRPO reinforcement learning with an execution reward, on top of the SFT adapter (Phase 5).

SFT taught the model to copy the gold SQL. Here it writes several SQL queries per question, each
one is executed, and it is trained towards the queries that returned the right result:

    1. Take a batch of Spider train questions and sample num_generations answers for each.
    2. Score every answer with reward.py (does it run, and is the result right?).
    3. Raise the probability of answers that beat the average for their question, lower the rest.
       A question where all answers score the same teaches nothing (logged: frac_reward_zero_std).

    - Starts from the SFT adapter (model.sft_adapter) and keeps training that same LoRA.
    - Same prompt as everywhere else (prompts.build_messages). Dev is never used here.
    - Questions are dropped if the gold SQL fails, is slow, or has a trivial result (reward.py),
      if the prompt is too long, or if their hardness is not in data.hardness.
    - fp16 only, never bf16 (the T4 and the GTX 1650 are both Turing).

Sessions on free Colab can end at any time, so the run can be split: --stop-after N saves a
checkpoint after N more steps, --resume continues it. final/ is written once max_steps is reached;
until then any checkpoint-*/ folder can be evaluated with infer.py --adapter.

Dry run (--dry-run): 2 steps on the longest prompts (the worst case for VRAM), then 3 on random
ones (the speed to expect), one save. Prints peak VRAM and the time a full run would take.

CLI:
    python -m text2sql.train_grpo --config configs/grpo_1.5b_colab.yaml --dry-run
    python -m text2sql.train_grpo --config configs/grpo_1.5b_colab.yaml --stop-after 50
    python -m text2sql.train_grpo --config configs/grpo_1.5b_colab.yaml --resume
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from tqdm import tqdm

from text2sql.db_utils import ROOT, db_path, execute, get_schema_ddl
from text2sql.evaluate import RESULTS_DIR
from text2sql.hardness import hardness
from text2sql.infer import resolve_model
from text2sql.prompts import PROMPT_VERSION, build_messages
from text2sql.reward import MAX_ROWS, REWARD_CORRECT, REWARD_ERROR, REWARD_RUNS, is_trivial, make_execution_reward
from text2sql.train_sft import load_config, prepare_output_dir, wandb_setting

DRY_RUN_LONGEST_STEPS, DRY_RUN_RANDOM_STEPS = 2, 3
GOLD_TIMEOUT_S = 0.5


def load_grpo_config(path: Path) -> dict:
    cfg = load_config(path)  # fp16, 4-bit and schema checks shared with SFT
    t = cfg["training"]
    if t["per_device_train_batch_size"] % t["num_generations"]:
        sys.exit("per_device_train_batch_size must be a multiple of num_generations (whole questions per batch).")
    if not t.get("max_steps", -1) > 0:
        sys.exit("training.max_steps must be set: it decides how long the run is.")
    if cfg["model"]["max_seq_length"] < cfg["data"]["max_prompt_tokens"] + t["max_completion_length"]:
        sys.exit("model.max_seq_length must fit data.max_prompt_tokens + training.max_completion_length.")
    return cfg


def questions_per_step(t: dict) -> int:
    return t["per_device_train_batch_size"] * t["gradient_accumulation_steps"] // t["num_generations"]


def build_rows(examples: list[dict], tokenizer, spider_dir: Path, max_prompt_tokens: int,
               levels: list[str]) -> tuple[list[dict], dict]:
    """One row per usable question (prompt, db_id, gold_sql), plus counts of what was dropped."""
    rows, schemas = [], {}
    dropped = Counter()
    for ex in tqdm(examples, desc="preparing questions", unit="q"):
        if hardness(ex["query"]) not in levels:
            dropped["hardness"] += 1
            continue
        path = db_path(ex["db_id"], spider_dir)
        gold = execute(path, ex["query"], GOLD_TIMEOUT_S, MAX_ROWS)
        if not gold.ok:
            dropped["gold_fails_or_slow"] += 1
            continue
        if is_trivial(gold.rows):
            dropped["trivial_result"] += 1
            continue
        if ex["db_id"] not in schemas:
            schemas[ex["db_id"]] = get_schema_ddl(path)
        prompt = build_messages(schemas[ex["db_id"]], ex["question"])
        n = len(tokenizer.apply_chat_template(prompt, add_generation_prompt=True, tokenize=True,
                                              return_dict=True)["input_ids"])
        if n > max_prompt_tokens:
            dropped["prompt_too_long"] += 1
            continue
        rows.append({"prompt": prompt, "db_id": ex["db_id"], "gold_sql": ex["query"], "prompt_tokens": n})
    return rows, {"total": len(examples), "kept": len(rows), "dropped": dict(dropped)}


def trend(log_history: list[dict], key: str) -> tuple[float, float] | None:
    """Average of a logged value over the first and the last quarter of the run."""
    values = [h[key] for h in log_history if h.get(key) is not None]
    if len(values) < 4:
        return None
    q = len(values) // 4
    return sum(values[:q]) / q, sum(values[-q:]) / q


def average(log_history: list[dict], key: str) -> float:
    values = [h[key] for h in log_history if h.get(key) is not None]
    return sum(values) / len(values) if values else 0.0


def make_step_callback(stop_after: int | None):
    from transformers import TrainerCallback

    class StepCallback(TrainerCallback):
        """Times every step, and ends the session with a checkpoint after `stop_after` steps."""

        def __init__(self):
            self.seconds: list[float] = []

        def on_train_begin(self, args, state, control, **kwargs):
            self.first_step = state.global_step
            self.last = time.perf_counter()

        def on_step_end(self, args, state, control, **kwargs):
            now = time.perf_counter()
            self.seconds.append(now - self.last)
            self.last = now
            if stop_after and state.global_step - self.first_step >= stop_after:
                control.should_save = control.should_training_stop = True
            return control

    return StepCallback()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True, help="e.g. configs/grpo_1.5b_colab.yaml")
    p.add_argument("--dry-run", action="store_true", help="5 steps: check VRAM and speed")
    p.add_argument("--stop-after", type=int, help="save a checkpoint and stop after N steps of this session")
    p.add_argument("--resume", action="store_true", help="continue from the latest checkpoint")
    p.add_argument("--overwrite", action="store_true", help="delete this run's outputs and start over")
    p.add_argument("--no-wandb", action="store_true", help="don't log to W&B even if a key is set")
    args = p.parse_args()

    cfg = load_grpo_config(args.config)
    m, data, t = cfg["model"], cfg["data"], dict(cfg["training"])
    seed = cfg.get("seed", 3407)
    sft_adapter = ROOT / m["sft_adapter"]
    if not (sft_adapter / "adapter_config.json").is_file():
        sys.exit(f"SFT adapter not found: {sft_adapter}\nGRPO starts from it. On Colab, upload the SFT zip and unzip it first.")
    base_model = json.loads((sft_adapter / "adapter_config.json").read_text())["base_model_name_or_path"]
    run_name = cfg["run_name"] + ("_dryrun" if args.dry_run else "")
    out_dir = ROOT / t.pop("output_dir")
    if args.dry_run:
        out_dir = out_dir.with_name(out_dir.name + "_dryrun")
    prepare_output_dir(out_dir, dry_run=args.dry_run, resume=args.resume, overwrite=args.overwrite)
    t["report_to"] = wandb_setting(cfg, dry_run=args.dry_run, no_wandb=args.no_wandb)

    import unsloth  # noqa: F401  (must be imported before transformers / trl / peft)
    import torch
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer
    from unsloth import FastLanguageModel

    if not torch.cuda.is_available():
        sys.exit("No CUDA GPU found.")
    # An adapter folder loads its base model and the LoRA weights, ready to be trained further.
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=resolve_model(m["sft_adapter"]),
        max_seq_length=m["max_seq_length"],
        dtype=torch.float16,  # explicit fp16: Turing GPUs have no bf16
        load_in_4bit=True,
        use_gradient_checkpointing=m["use_gradient_checkpointing"],
    )

    # --- questions ---
    spider_dir = ROOT / data["spider_dir"]
    examples = [ex for name in data["train_files"] for ex in json.loads((spider_dir / name).read_text())]
    rows, stats = build_rows(examples, tokenizer, spider_dir, data["max_prompt_tokens"], data["hardness"])
    per_step, full_steps = questions_per_step(t), t["max_steps"]
    print(f"questions: kept {stats['kept']:,} of {stats['total']:,}, dropped {stats['dropped']}")
    print(f"each step: {per_step} questions x {t['num_generations']} answers; {full_steps} steps = "
          f"{per_step * full_steps:,} questions")
    if len(rows) < (DRY_RUN_LONGEST_STEPS + DRY_RUN_RANDOM_STEPS) * per_step:
        sys.exit("Too few usable questions. Check data.train_files, data.hardness and data.max_prompt_tokens.")
    if args.dry_run:
        n_long = DRY_RUN_LONGEST_STEPS * per_step
        rows.sort(key=lambda r: -r["prompt_tokens"])
        rows = rows[:n_long] + random.Random(seed).sample(rows[n_long:], DRY_RUN_RANDOM_STEPS * per_step)
        n = DRY_RUN_LONGEST_STEPS + DRY_RUN_RANDOM_STEPS
        t.update(max_steps=n, save_steps=n, save_total_limit=1, logging_steps=1, shuffle_dataset=False)

    eos = model.generation_config.eos_token_id
    end_tokens = {tokenizer.eos_token_id, *(eos if isinstance(eos, list) else [eos])} - {None}
    callback = make_step_callback(None if args.dry_run else args.stop_after)
    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=make_execution_reward(spider_dir, end_tokens),
        train_dataset=Dataset.from_list([{k: r[k] for k in ("prompt", "db_id", "gold_sql")} for r in rows]),
        callbacks=[callback],
        args=GRPOConfig(output_dir=str(out_dir), run_name=run_name, seed=seed, data_seed=seed, **t),
    )
    # trl turns the LoRA weights of 4-bit models into bf16, which Turing GPUs can't train. Unsloth
    # prevents that; this makes sure of it.
    trainable = [w for w in trainer.model.parameters() if w.requires_grad]
    for w in trainable:
        if w.dtype == torch.bfloat16:
            w.data = w.data.float()
    if not trainable:
        sys.exit("The SFT adapter was loaded without trainable weights.")

    torch.cuda.reset_peak_memory_stats()
    resume_cmd = f"python -m text2sql.train_grpo --config {args.config} --resume"
    try:
        trainer.train(resume_from_checkpoint=True if args.resume else None)
    except KeyboardInterrupt:
        sys.exit("\nStopped." if args.dry_run else
                 f"\nStopped. Continue from the last checkpoint (every {t['save_steps']} steps):\n  {resume_cmd}")
    except torch.cuda.OutOfMemoryError:
        sys.exit(f"\nOut of GPU memory. In {args.config}, lower data.max_prompt_tokens first (drops the largest "
                 "schemas), then num_generations together with per_device_train_batch_size. Run the dry run again.")

    step, log = trainer.state.global_step, trainer.state.log_history
    finished = step >= t["max_steps"]
    peak_alloc = torch.cuda.max_memory_allocated() / 1024**3
    peak_reserved = torch.cuda.max_memory_reserved() / 1024**3
    gpu_total = torch.cuda.get_device_properties(0).total_memory / 1024**3
    # The first step includes compilation; in a dry run only the random questions are typical.
    typical = callback.seconds[DRY_RUN_LONGEST_STEPS if args.dry_run else 1:] or callback.seconds
    s_per_step = sum(typical) / max(len(typical), 1)
    trends = {k: trend(log, k) for k in ("reward", "sql_correct", "sql_runs", "frac_reward_zero_std")}

    import peft
    import transformers
    import trl

    summary = {
        "run_name": run_name,
        "dry_run": args.dry_run,
        "resumed": args.resume,
        "finished": finished,
        "config_file": str(args.config),
        "config": cfg,
        "base_model": base_model,
        "started_from": m["sft_adapter"],
        "prompt_version": PROMPT_VERSION,
        "reward": {"correct": REWARD_CORRECT, "runs": REWARD_RUNS, "error": REWARD_ERROR, "value_fix": True},
        "data": stats,
        "global_steps": step,
        "questions_per_step": per_step,
        "first_vs_last_quarter": {k: [round(x, 4) for x in v] if v else None for k, v in trends.items()},
        "seconds_per_step": round(s_per_step, 1),
        "session_minutes": round(sum(callback.seconds) / 60, 1),
        "peak_vram_allocated_gb": round(peak_alloc, 3),
        "peak_vram_reserved_gb": round(peak_reserved, 3),
        "gpu": torch.cuda.get_device_name(0),
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "unsloth": unsloth.__version__, "transformers": transformers.__version__,
                     "trl": trl.__version__, "peft": peft.__version__},
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if finished:
        final_dir = out_dir / "final"
        trainer.save_model(str(final_dir))
        tokenizer.save_pretrained(str(final_dir))
        (final_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if not args.dry_run:
        res_dir = RESULTS_DIR / run_name
        res_dir.mkdir(parents=True, exist_ok=True)
        (res_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        (res_dir / "train_log.json").write_text(json.dumps(log, indent=1) + "\n")

    line = "=" * 70
    print(f"\n{line}\nRun:          {run_name}   step {step} of {t['max_steps']}")
    print(f"Time:         {sum(callback.seconds) / 60:.1f} min this session, {s_per_step:.0f} s per step")
    print(f"Peak VRAM:    {peak_alloc:.2f} GB allocated, {peak_reserved:.2f} GB reserved (GPU has {gpu_total:.2f} GB)")
    for key, label in (("reward", "Reward:      "), ("sql_correct", "SQL correct: "), ("sql_runs", "SQL runs:    ")):
        if trends[key] and not args.dry_run:
            print(f"{label} {trends[key][0]:.3f} -> {trends[key][1]:.3f}   (first -> last quarter of the steps so far)")
    print(f"Useful:       {1 - average(log, 'frac_reward_zero_std'):.0%} of the questions had both better and worse answers "
          "(the others teach nothing)")
    if args.dry_run:
        correct = average(log, "sql_correct")
        print(f"SQL correct:  {correct:.0%} of the sampled answers")
        if correct == 0:
            print("              WARNING: not one correct answer. Something is wrong, don't start the full run.")
        print(f"Full run:     {full_steps} steps, ~{full_steps * s_per_step / 3600:.1f} h estimated from random questions")
    elif finished:
        print(f"Adapter:      {(out_dir / 'final').relative_to(ROOT)}")
    else:
        print(f"Paused:       {out_dir.relative_to(ROOT)}/checkpoint-{step}. Continue with:\n              {resume_cmd}")
    print(line)


if __name__ == "__main__":
    main()
