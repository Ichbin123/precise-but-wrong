#!/usr/bin/env python
"""Conservative scanner for paths, credentials, and author-identifying strings.

This is not a proof of anonymization. It is a first-pass guard before release.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

SKIP_DIRS = {".git", ".venv", "__pycache__", "outputs", "data", ".mypy_cache", ".pytest_cache"}
SKIP_EXTS = {".png", ".pdf", ".jpg", ".jpeg", ".gif", ".zip", ".pkl", ".parquet", ".gz"}
PATTERNS = [
    ("absolute_unix_path", re.compile(r"/(Users|home|mnt|Volumes)/[^\s'\"]+")),
    ("windows_user_path", re.compile(r"[A-Za-z]:\\\\Users\\\\[^\s'\"]+")),
    ("email", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}")),
    ("token_like", re.compile(r"(?i)(api[_-]?key|secret|token|password)\s*[:=]")),
    ("wandb_url", re.compile(r"wandb\.ai/[^\s'\"]+")),
    ("github_personal_remote", re.compile(r"github\.com[:/][A-Za-z0-9_.-]+/")),
]


def iter_files(root: Path):
    for p in root.rglob("*"):
        if p.is_dir():
            continue
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        if p.suffix.lower() in SKIP_EXTS:
            continue
        yield p


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    args = parser.parse_args()
    root = Path(args.root)
    found = 0
    for path in iter_files(root):
        try:
            text = path.read_text(errors="ignore")
        except Exception:
            continue
        for name, pat in PATTERNS:
            for m in pat.finditer(text):
                line_no = text.count("\n", 0, m.start()) + 1
                snippet = m.group(0)[:120]
                print(f"{path}:{line_no}: [{name}] {snippet}")
                found += 1
    if found:
        raise SystemExit(f"Found {found} possible anonymization issue(s). Inspect manually.")
    print("No obvious anonymization issues found by the conservative scanner.")


if __name__ == "__main__":
    main()
