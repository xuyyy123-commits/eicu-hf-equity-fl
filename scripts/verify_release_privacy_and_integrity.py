# -*- coding: utf-8 -*-
"""Automated privacy, PhysioNet DUA, zero-overlap, secret, and syntax audit for GitHub release."""
from __future__ import annotations

import py_compile
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]

# Gitignored local runtime/environment directories created during Track A/B reproduction
LOCAL_IGNORED_ROOT_DIRS = {
    ".git", ".venv", "venv", "__pycache__", ".ipynb_checkpoints",
    "eICU", "data", "figures_repro", "jbhi_experiments",
}

FORBIDDEN_ID_COLS = {
    "patientunitstayid", "uniquepid", "patienthealthsystemstayid",
    "hospitalid", "subject_id", "hadm_id", "stay_id",
}
FORBIDDEN_EXTS = {".gz", ".parquet", ".feather", ".h5", ".pkl"}
FORBIDDEN_TOKENS = [
    "FedSparse", "OverSelect-Deadline", "Stale-Buffered", "Deadline-Drop",
    "Shamir", "MIMIC-IV", "HotCRP", "ICDCS", "A45_unified",
    "zhouchunjie", "徐健洋", "jungkkk", "10.0.131.17", "HexHub",
]


def is_local_ignored(fp: Path) -> bool:
    rel = fp.relative_to(REPO)
    if rel.parts and rel.parts[0] in LOCAL_IGNORED_ROOT_DIRS:
        return True
    if len(rel.parts) >= 2 and rel.parts[0] == "results" and rel.parts[1].endswith("_repro"):
        return True
    return "__pycache__" in rel.parts


failures = []

# If inside a git worktree, ensure git NEVER tracks any file in ignored/private dirs or forbidden extensions
if (REPO / ".git").exists():
    proc = subprocess.run(["git", "-C", str(REPO), "ls-files"], capture_output=True, text=True)
    if proc.returncode == 0:
        for line in proc.stdout.splitlines():
            rel_p = Path(line.strip())
            if not line.strip():
                continue
            if rel_p.suffix.lower() in FORBIDDEN_EXTS:
                failures.append(f"GIT_TRACKED_FORBIDDEN_EXT: {rel_p}")
            if any(p in ("eICU", "data", "private_data", "private_predictions") for p in rel_p.parts):
                failures.append(f"GIT_TRACKED_PRIVATE_PATH: {rel_p}")

for fp in sorted(REPO.rglob("*")):
    if not fp.is_file() or is_local_ignored(fp):
        continue
    if fp.suffix.lower() in FORBIDDEN_EXTS:
        failures.append(f"FORBIDDEN_FILE_EXT: {fp.relative_to(REPO)}")
    if any(part in ("private_data", "private_predictions") for part in fp.parts):
        failures.append(f"FORBIDDEN_PRIVATE_DIR: {fp.relative_to(REPO)}")

csv_count = 0
for fp in sorted(REPO.rglob("*.csv")):
    if is_local_ignored(fp):
        continue
    csv_count += 1
    try:
        cols = {c.strip().lower() for c in pd.read_csv(fp, nrows=1).columns}
    except pd.errors.EmptyDataError:
        continue
    hit = cols & FORBIDDEN_ID_COLS
    if hit:
        failures.append(f"PRIVACY_COL_HIT: {fp.relative_to(REPO)} -> {sorted(hit)}")

text_exts = {".py", ".R", ".md", ".csv", ".json", ".txt", ".yml", ".yaml", ".sha256"}
text_count = 0
for fp in sorted(REPO.rglob("*")):
    if not fp.is_file() or is_local_ignored(fp):
        continue
    if fp.name == "verify_release_privacy_and_integrity.py":
        continue
    if fp.suffix.lower() in text_exts or fp.name in ("LICENSE", ".gitignore"):
        text_count += 1
        txt = fp.read_text(encoding="utf-8", errors="ignore")
        for tok in FORBIDDEN_TOKENS:
            if re.search(re.escape(tok), txt, flags=re.I):
                failures.append(f"FORBIDDEN_TOKEN({tok}): {fp.relative_to(REPO)}")

py_count = 0
for fp in sorted((REPO / "scripts").rglob("*.py")):
    py_count += 1
    try:
        py_compile.compile(str(fp), doraise=True)
    except py_compile.PyCompileError as exc:
        failures.append(f"SYNTAX_ERR: {fp.relative_to(REPO)} -> {exc}")

print(f"Scanned: {csv_count} CSVs | {text_count} text files | {py_count} Python scripts")
if failures:
    print(f"FAILED ({len(failures)} issues):")
    for item in failures:
        print("  -", item)
    sys.exit(1)
print("PASS: 0 privacy columns, 0 raw data files, 0 conference overlap tokens, 0 personal paths/IPs, 0 syntax errors.")
