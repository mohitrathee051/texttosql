"""text2sql: fine-tune a small open LLM (Qwen2.5-Coder 0.5B/1.5B) for Text-to-SQL on Spider
and compare it with a frontier API model on execution accuracy, cost and latency.

Modules:
    prompts       shared prompt construction (schema serialization, chat templates, SQL extraction)
    db_utils      safe, read-only SQLite access with timeouts and schema introspection
    evaluate      execution-based evaluation harness (Phase 1)
    baseline_api  frontier API baseline runner with cost/latency accounting (Phase 2)
    train_sft     QLoRA supervised fine-tuning with Unsloth + TRL (Phase 3)
    infer         local model inference producing predictions for evaluate (Phases 2-6)

NOTE: in any module that touches models, `import unsloth` must come before
transformers / trl / peft so Unsloth can patch them.
"""

__version__ = "0.1.0"
