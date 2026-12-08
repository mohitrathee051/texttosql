"""SQLite helpers for executing predicted and gold SQL safely (Phase 1).

Job: everything that touches a Spider database goes through here, so that execution
is consistent between evaluation, the self-correction loop and the Gradio demo.

Responsibilities:
    - Resolve a db_id to data/raw/spider/database/<db_id>/<db_id>.sqlite (and
      test_database/ for the test split).
    - Open connections read-only (URI "file:...?mode=ro") so a model-generated
      DROP/UPDATE can never modify the benchmark databases.
    - Execute a query with a wall-clock timeout (sqlite3 progress handler that aborts
      after N seconds) and a row cap, returning rows or a structured error.
    - Classify failures into error categories used in error analysis:
      syntax_error, no_such_table, no_such_column, ambiguous_column, timeout,
      other_runtime_error, empty_prediction.
    - Introspect schemas (tables, columns, types, primary/foreign keys, sample rows)
      for prompts.py.
    - Handle Spider quirks: text_factory that tolerates non-UTF-8 bytes; databases
      with mixed-case identifiers.
"""
