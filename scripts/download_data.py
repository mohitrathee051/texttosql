"""Download the Spider 1.0 Text-to-SQL dataset (questions + SQLite databases).

Source: the official release linked from https://yale-lily.github.io/spider
(Google Drive file `spider_data.zip`, ~206 MB). It contains everything we need:

    data/raw/spider/
        train_spider.json, train_others.json   # 7,000 + 1,659 training examples
        dev.json                               # 1,034 dev examples (our main eval set)
        test.json                              # held-out test questions
        tables.json, test_tables.json          # schema metadata (tables/columns/keys)
        *_gold.sql                             # gold SQL + db_id, one per line
        database/<db_id>/<db_id>.sqlite        # SQLite DBs for train + dev
        test_database/<db_id>/<db_id>.sqlite   # SQLite DBs for test

If the automatic download fails (Google Drive quota / blocked network), download
manually and point the script at the zip:

    1. Open https://yale-lily.github.io/spider and click the "Spider Dataset" link
       (Google Drive: https://drive.google.com/file/d/1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J/view)
    2. Save spider_data.zip anywhere, e.g. data/raw/spider_data.zip
    3. python scripts/download_data.py --zip data/raw/spider_data.zip

Usage:
    python scripts/download_data.py             # download + extract + verify
    python scripts/download_data.py --force     # re-download even if present
    python scripts/download_data.py --verify    # only verify an existing extraction
"""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import sys
import urllib.request
import zipfile
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
SPIDER_DIR = RAW_DIR / "spider"
ZIP_PATH = RAW_DIR / "spider_data.zip"

GDRIVE_ID = "1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J"
# `confirm=t` skips Drive's "can't scan this file for viruses" interstitial for large files.
GDRIVE_URL = f"https://drive.usercontent.google.com/download?id={GDRIVE_ID}&export=download&confirm=t"

REQUIRED = ["train_spider.json", "train_others.json", "dev.json", "tables.json", "database"]


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "text2sql-downloader/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        ctype = resp.headers.get("Content-Type", "")
        if "text/html" in ctype:
            raise RuntimeError("Google Drive returned an HTML page instead of the zip "
                               "(quota exceeded or link changed). Use the manual steps in this script's docstring.")
        total = int(resp.headers.get("Content-Length", 0)) or None
        with open(tmp, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar:
            while chunk := resp.read(1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    tmp.rename(dest)


def extract(zip_path: Path, out_dir: Path) -> None:
    """Extract the zip into out_dir, stripping the archive's top-level folder and macOS junk."""
    if not zipfile.is_zipfile(zip_path):
        raise RuntimeError(f"{zip_path} is not a valid zip file")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_root = out_dir.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        members = [m for m in zf.infolist()
                   if not m.filename.startswith("__MACOSX") and "/._" not in m.filename
                   and not m.filename.endswith(".DS_Store")]
        tops = {m.filename.split("/", 1)[0] for m in members}
        strip = len(tops) == 1  # e.g. everything lives under spider_data/
        for m in tqdm(members, desc="extracting", unit="file"):
            rel = m.filename.split("/", 1)[1] if strip and "/" in m.filename else m.filename
            if not rel or m.is_dir():
                continue
            target = (out_dir / rel).resolve()
            if not target.is_relative_to(out_root):  # zip-slip guard
                raise RuntimeError(f"unsafe path in archive: {m.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(m) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)


def verify(spider_dir: Path) -> bool:
    print(f"\nVerifying {spider_dir.relative_to(ROOT)}")
    missing = [r for r in REQUIRED if not (spider_dir / r).exists()]
    if missing:
        print(f"  MISSING: {missing}")
        return False

    def load(name: str) -> list:
        p = spider_dir / name
        return json.loads(p.read_text()) if p.exists() else []

    splits = {n: load(n) for n in ["train_spider.json", "train_others.json", "dev.json", "test.json"]}
    for name, rows in splits.items():
        print(f"  {name:20s} {len(rows):>6,} examples")
    print(f"  {'tables.json':20s} {len(load('tables.json')):>6,} schemas")

    ok = True
    for db_root in ["database", "test_database"]:
        dbs = sorted((spider_dir / db_root).glob("*/*.sqlite"))
        if dbs:
            print(f"  {db_root + '/':20s} {len(dbs):>6,} SQLite databases")

    # Every train/dev db_id must have a database file.
    for split in ["train_spider.json", "train_others.json", "dev.json"]:
        need = {ex["db_id"] for ex in splits[split]}
        absent = [d for d in need if not (spider_dir / "database" / d / f"{d}.sqlite").exists()]
        if absent:
            ok = False
            print(f"  {split}: {len(absent)} db_ids have no .sqlite file, e.g. {absent[:5]}")

    # Sanity: execute the first dev gold query against its database (read-only).
    if splits["dev.json"]:
        ex = splits["dev.json"][0]
        db = spider_dir / "database" / ex["db_id"] / f"{ex['db_id']}.sqlite"
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            rows = con.execute(ex["query"]).fetchall()
            print(f"  sample dev query on '{ex['db_id']}': {ex['question']!r} -> {rows[:3]}")
        finally:
            con.close()

    print("  OK" if ok else "  FAILED")
    return ok


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--zip", type=Path, help="use an already-downloaded spider_data.zip")
    p.add_argument("--force", action="store_true", help="re-download and re-extract")
    p.add_argument("--verify", action="store_true", help="only verify the existing extraction")
    p.add_argument("--keep-zip", action="store_true", help="keep the zip after extracting")
    args = p.parse_args()

    if args.verify:
        sys.exit(0 if verify(SPIDER_DIR) else 1)

    if (SPIDER_DIR / "dev.json").exists() and not args.force:
        print(f"Spider already present at {SPIDER_DIR.relative_to(ROOT)} (use --force to redo).")
        sys.exit(0 if verify(SPIDER_DIR) else 1)

    zip_path = args.zip or ZIP_PATH
    if args.zip is None and (args.force or not ZIP_PATH.exists()):
        print(f"Downloading Spider from Google Drive -> {ZIP_PATH.relative_to(ROOT)}")
        try:
            download(GDRIVE_URL, ZIP_PATH)
        except Exception as e:
            sys.exit(f"Download failed: {e}\nSee the manual download steps at the top of {Path(__file__).name}.")

    if args.force and SPIDER_DIR.exists():
        shutil.rmtree(SPIDER_DIR)
    extract(zip_path, SPIDER_DIR)
    if args.zip is None and not args.keep_zip:
        ZIP_PATH.unlink(missing_ok=True)

    sys.exit(0 if verify(SPIDER_DIR) else 1)


if __name__ == "__main__":
    main()
