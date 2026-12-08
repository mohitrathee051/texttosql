"""Prompt construction shared by every model in the project (Phase 1+).

Job: be the single source of truth for what a model sees, so the untuned baselines,
the API baseline, SFT training data and inference all use byte-identical prompts.
A comparison across models is only fair if the prompt is held constant.

Responsibilities:
    - Serialize a database schema for the prompt. Default format: the CREATE TABLE
      DDL read from sqlite_master (keeps types, PKs and FKs). Alternatives explored in
      Phase 4: compact "table(col, col, ...)" lines, FK lists, and N sample rows per
      table to show value formats.
    - Build chat messages (system + user) from (schema, question); for SFT, append the
      gold SQL as the assistant turn so the trainer can mask the prompt tokens.
    - Extract the SQL from a raw model response: strip ```sql fences, leading prose and
      trailing semicolons/explanations; return a single statement.
    - Build the self-correction prompt for Phase 4 (previous SQL + SQLite error -> retry).

Token budget (Qwen2.5 tokenizer, full DDL, measured on Spider): dev max 997 tokens;
train p95 1330, p99 2180, max 2317. Keep max_seq_length >= 1024 for evaluation.
"""
