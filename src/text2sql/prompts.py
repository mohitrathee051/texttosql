"""Prompt construction shared by every model in the project.

Single source of truth for what a model sees, so the untuned baselines, the Groq
baseline, SFT training data and inference all use byte-identical prompts. A comparison
across models is only fair if the prompt is held constant.

    build_messages(schema, question)        -> chat messages (system + user)
    build_messages(schema, question, sql)   -> same + the gold SQL as the assistant turn (for SFT)
    build_correction_messages(...)          -> same prompt + the failed SQL and its error (Phase 4)
    extract_sql(model_output)               -> the single SQL statement inside a response

Schema format (v1): the database's CREATE TABLE statements from sqlite_master
(db_utils.get_schema_ddl), which keeps column types and primary/foreign keys. Phase 4
will try alternatives (compact table(col, ...) lines, sample rows).

Token budget (Qwen2.5 tokenizer, full DDL): dev max ~1k tokens; train p95 1330,
p99 2180, max 2317. Keep max_seq_length >= 1024 + max_new_tokens for evaluation.
"""

from __future__ import annotations

import re

PROMPT_VERSION = "v1-ddl"

SYSTEM_PROMPT = (
    "You are an expert SQLite assistant. Given a database schema and a question, "
    "reply with a single SQLite query and nothing else."
)


def format_user_prompt(schema: str, question: str) -> str:
    return f"Schema:\n{schema}\n\nQuestion: {question}"


def build_messages(schema: str, question: str, sql: str | None = None) -> list[dict]:
    """Chat messages for one example; with `sql`, the answer is appended for training."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": format_user_prompt(schema, question)},
    ]
    if sql is not None:
        messages.append({"role": "assistant", "content": sql})
    return messages


CORRECTION_VERSION = "v1-error-hint"


def build_correction_messages(schema: str, question: str, failed_sql: str, error: str,
                              hint: str = "") -> list[dict]:
    """The original conversation, then the SQL that failed and what SQLite said about it."""
    feedback = f"SQLite could not run that query.\nError: {error}\n"
    if hint:
        feedback += f"Hint: {hint}\n"
    feedback += "Reply with the corrected SQLite query and nothing else."
    return build_messages(schema, question, failed_sql) + [{"role": "user", "content": feedback}]


_FENCE = re.compile(r"```[ \t]*(?:sql|sqlite)?[ \t]*\n?(.*?)(?:```|$)", flags=re.S | re.I)
# Where the SQL starts, most specific first, so prose like "To select the names..." is skipped:
# a line starting with SELECT / WITH x AS, then an uppercase SELECT anywhere, then any "select".
_SQL_START = (
    re.compile(r"^[ \t]*(?:SELECT\b|WITH\s+(?:RECURSIVE\s+)?\w+\s+AS\b)", flags=re.I | re.M),
    re.compile(r"\bSELECT\b"),
    re.compile(r"\bselect\b", flags=re.I),
)


def _split_quoted(sql: str) -> list[tuple[str, bool]]:
    """Split SQL into (text, is_quoted) pieces; quotes are ' " and `, doubled quotes ('it''s') work."""
    pieces, start, quote = [], 0, None
    for i, ch in enumerate(sql):
        if quote:
            if ch == quote:
                pieces.append((sql[start:i + 1], True))
                start, quote = i + 1, None
        elif ch in "'\"`":
            pieces.append((sql[start:i], False))
            start, quote = i, ch
    pieces.append((sql[start:], quote is not None))
    return [p for p in pieces if p[0]]


def normalize_sql(sql: str) -> str:
    """Tidy a gold SQL training target without changing what it means.

    Spider's gold queries have spacing like "name ,  age" and "( SELECT ... )", newlines and
    some trailing semicolons. Outside quoted strings this collapses whitespace to one space,
    drops spaces before commas and inside parentheses, and removes the trailing semicolon.
    Quoted strings are left untouched. Used for SFT targets only (the model learns to write
    "SELECT name, age FROM ..."); the evaluation always runs the original gold SQL.
    """
    out = []
    for text, quoted in _split_quoted(sql.strip()):
        if not quoted:
            text = re.sub(r"\s+", " ", text)
            text = re.sub(r" (?=[,)])", "", text)
            text = re.sub(r"(?<=\() ", "", text)
        out.append(text)
    return "".join(out).strip().rstrip(";").strip()


def _first_statement(sql: str) -> str:
    """Text up to the first semicolon that is not inside a quoted string or identifier."""
    quote = None
    for i, ch in enumerate(sql):
        if quote:
            if ch == quote:
                quote = None
        elif ch in "'\"`":
            quote = ch
        elif ch == ";":
            return sql[:i]
    return sql


def extract_sql(text: str | None) -> str:
    """Best-effort extraction of one SQL statement from a model response.

    Handles ```sql fences (closed or cut off), leading prose ("Here is the query: SELECT ..."),
    trailing explanations after a blank line, and several statements (keeps the first).
    """
    text = (text or "").strip()
    m = _FENCE.search(text)
    if m:
        text = m.group(1)
    for pattern in _SQL_START:
        start = pattern.search(text)
        if start:
            text = text[start.start():]
            break
    text = re.split(r"\n\s*\n", text.strip(), maxsplit=1)[0]  # drop prose after a blank line
    return _first_statement(text).strip()
