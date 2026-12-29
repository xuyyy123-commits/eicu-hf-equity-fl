# -*- coding: utf-8 -*-
"""Automated privacy, PhysioNet DUA, zero-overlap, secret, and syntax audit for GitHub release."""
from __future__ import annotations

import py_compile
import re
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]

FORBIDDEN_ID_COLS = {
    "patientunitstayid", "uniquepid", "patienthealthsystemstayid",
    "hospitalid", "subject_id", "hadm_id", "stay_id",
}
FORBIDDEN_EXTS = {".gz", ".parquet", ".feather", ".h5", ".pkl"}
FORBIDDEN_TOKENS = [
    "FedSparse", "OverSelect-Deadline", "Stale-Buffered", "Deadline-Drop",
    "Shamir", "MIMIC-IV", "HotCRP", "A45_unified",
    "zhouchunjie", "徐健洋", "jungkkk", "10.0.131.17", "HexHub",
]

failures = []

# 1. No raw data / binary private files
for fp in sorted(REPO.rglob("*")):
    if ".git" in fp.parts or not fp.is_file():
        continue
    if fp.suffix.lower() in FORBIDDEN_EXTS:
        failures.append(f"FORBIDDEN_FILE_EXT: {fp.relative_to(REPO)}")
    if any(part in ("private_data", "private_predictions") for part in fp.parts):
        failures.append(f"FORBIDDEN_PRIVATE_DIR: {fp.relative_to(REPO)}")

# 2. Zero forbidden patient/hospital identifier columns across all CSVs
csv_count = 0
for fp in sorted(REPO.rglob("*.csv")):
    if ".git" in fp.parts:
        continue
    csv_count += 1
    if fp.stat().st_size == 0:
        continue
    cols = {c.strip().lower() for c in pd.read_csv(fp, nrows=1).columns}
    hit = cols & FORBIDDEN_ID_COLS
    if hit:
        failures.append(f"PRIVACY_COL_HIT: {fp.relative_to(REPO)} -> {sorted(hit)}")

# 3. Zero forbidden conference-overlap or personal/server tokens across all text files
text_exts = {".py", ".md", ".csv", ".json", ".txt", ".yml", ".yaml", ".sha256"}
text_count = 0
for fp in sorted(REPO.rglob("*")):
    if ".git" in fp.parts or not fp.is_file() or fp.name == "verify_release_privacy_and_integrity.py":
        continue
    if fp.suffix.lower() in text_exts or fp.name in ("LICENSE", ".gitignore"):
        text_count += 1
        txt = fp.read_text(encoding="utf-8", errors="ignore")
        for tok in FORBIDDEN_TOKENS:
            if re.search(re.escape(tok), txt, flags=re.I):
                failures.append(f"FORBIDDEN_TOKEN({tok}): {fp.relative_to(REPO)}")

# 4. Syntax-check every Python script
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
