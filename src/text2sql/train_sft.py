"""QLoRA supervised fine-tuning on Spider train with Unsloth + TRL (Phase 3).

Job: read a YAML config from configs/, fine-tune Qwen2.5-Coder in 4-bit with LoRA
adapters on a 4 GB GTX 1650, and save the adapter to outputs/<run_name>/.

Hard constraints (Turing, sm_75, 4 GB VRAM):
    - fp16 only, never bf16 (no bf16 hardware; pass dtype=torch.float16 and
      fp16=True, bf16=False explicitly rather than trusting auto-detection).
    - load_in_4bit=True (NF4), per_device_train_batch_size=1 with gradient
      accumulation, use_gradient_checkpointing="unsloth", optim adamw_8bit.
    - max_seq_length from the config (2048 for 0.5B, 1536 for 1.5B); examples longer
      than that are dropped, never truncated, so the SQL target is never cut off.

Responsibilities:
    - Build the SFT dataset from train_spider.json + train_others.json using prompts.py
      (identical prompts to inference), with the loss on assistant tokens only.
    - Hold out a small slice of Spider dev for periodic eval loss; full execution-based
      evaluation happens afterwards via infer.py + evaluate.py.
    - Log to Weights & Biases (project from config; WANDB_API_KEY in .env), report peak
      VRAM and tokens/sec, save adapter + tokenizer + the resolved config.

CLI (planned):
    python -m text2sql.train_sft --config configs/sft_0.5b.yaml [--max-steps 20]
"""
