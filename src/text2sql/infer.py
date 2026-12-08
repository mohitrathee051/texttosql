"""Local inference: generate SQL for a Spider split with a base or fine-tuned model.

Job: turn (model, split) into a predictions JSONL that evaluate.py scores. Used for the
untuned baselines (Phase 2), the fine-tuned adapters (Phase 3), self-correction
(Phase 4), and the merged / GGUF models (Phase 6).

Responsibilities:
    - Load a base model in 4-bit fp16 via Unsloth, optionally with a LoRA adapter from
      outputs/<run>/; FastLanguageModel.for_inference() for faster generation.
    - Greedy decoding (do_sample=False), a max_new_tokens cap, prompts from prompts.py.
    - Record per-example latency and token counts (cost_usd = 0 for local models;
      optionally an electricity estimate from GPU power draw).
    - Optional self-correction loop: execute the prediction via db_utils; on a SQLite
      error, re-prompt with the error message up to N times.
    - Expose generate_sql(question, db_id) for the Gradio app in app/.

CLI (planned):
    python -m text2sql.infer --model unsloth/Qwen2.5-Coder-1.5B-Instruct \
        [--adapter outputs/sft_1.5b] --split dev --out results/<run>/predictions.jsonl
"""
