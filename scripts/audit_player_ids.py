"""Audit PLAYER_ID / player_id consistency across data/*.csv (run from repo root)."""

from __future__ import annotations

import re
import sys


def _safe(s: object) -> str:
    t = repr(s) if not isinstance(s, str) else s
    return t.encode("ascii", "backslashreplace").decode("ascii")


if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
from collections import defaultdict
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"

ID_KEYS = {"player_id", "personid", "person_id"}
NAME_KEYS = {"player_name", "player", "name", "full_name"}


def norm_id(v):
    if pd.isna(v):
        return None
    s = str(v).strip()
    if not s or s.lower() == "nan":
        return None
    try:
        f = float(s)
        if f == int(f):
            return int(f)
        return f
    except ValueError:
        return s


def norm_name(s):
    if pd.isna(s):
        return None
    t = str(s).strip()
    return t if t and t.lower() != "nan" else None


def find_cols(cols: list[str]) -> tuple[str | None, str | None]:
    cols_lower = {c.lower().replace(" ", "_"): c for c in cols}
    id_col = None
    for k, orig in cols_lower.items():
        if k in ID_KEYS or "player_id" in k:
            id_col = orig
            break
    if id_col is None:
        for c in cols:
            if c.upper() == "PLAYER_ID":
                id_col = c
                break
    name_col = None
    for k, orig in cols_lower.items():
        if k in NAME_KEYS:
            name_col = orig
            break
    if name_col is None:
        for c in cols:
            if c.upper() == "PLAYER_NAME":
                name_col = c
                break
    return id_col, name_col


def main() -> None:
    id_to_names: dict[object, set[str]] = defaultdict(set)
    file_issues: list[tuple[str, str]] = []
    jokic_files: list[tuple[str, object, str | None]] = []

    for path in sorted(DATA.rglob("*.csv")):
        rel = path.relative_to(DATA)
        try:
            header = pd.read_csv(path, nrows=0)
        except Exception as e:
            file_issues.append((str(rel), f"header: {e}"))
            continue
        id_col, name_col = find_cols(header.columns.tolist())
        if id_col is None:
            continue
        try:
            df = pd.read_csv(path, low_memory=False)
        except Exception as e:
            file_issues.append((str(rel), f"read: {e}"))
            continue
        if id_col not in df.columns:
            continue
        if name_col is None:
            for _, row in df.iterrows():
                pid = norm_id(row[id_col])
                if pid is not None:
                    id_to_names[pid].add(f"<{rel}> [no name column]")
            continue
        sub = df[[id_col, name_col]].dropna(subset=[id_col])
        for pid_raw, g in sub.groupby(id_col, sort=False):
            names = {norm_name(x) for x in g[name_col].unique() if norm_name(x)}
            if len(names) > 1:
                file_issues.append(
                    (str(rel), f"ID {pid_raw} multiple names in file: {names}")
                )
        for _, row in sub.iterrows():
            pid = norm_id(row[id_col])
            nm = norm_name(row[name_col])
            if pid is None:
                continue
            if nm:
                id_to_names[pid].add(nm)
            if pid in (203999, "203999") or (
                nm and "joki" in nm.lower()
            ):
                jokic_files.append((str(rel), pid, nm))

    print("=== READ / WITHIN-FILE ISSUES (first 40) ===")
    for item in file_issues[:40]:
        print(" ", _safe(item))
    if len(file_issues) > 40:
        print(" ...", len(file_issues) - 40, "more")
    print()

    print("=== 203999 / JOKIC ROWS (file, id, name) ===")
    for t in sorted(set(jokic_files)):
        print(" ", _safe(t))
    print()

    print("=== GLOBAL: same PLAYER_ID, multiple DISTINCT names ===")
    n_multi = 0
    for pid, names in sorted(id_to_names.items(), key=lambda x: str(x[0])):
        clean = [n for n in names if not n.startswith("<")]
        if len(clean) > 1:
            n_multi += 1
            if n_multi <= 45:
                print(" ", pid, "->", _safe(sorted(names)))
    print(" total IDs with 2+ distinct names:", n_multi)
    print()

    simp: dict[str, set[object]] = defaultdict(set)
    for pid, names in id_to_names.items():
        for nm in names:
            if not nm or nm.startswith("<"):
                continue
            key = re.sub(r"[^a-z]", "", nm.lower())
            if len(key) >= 4:
                simp[key].add(pid)

    print("=== SAME simplified name, MULTIPLE IDs (sample; often different people) ===")
    collisions = [(k, sorted(v)) for k, v in simp.items() if len(v) > 1]
    collisions.sort(key=lambda x: -len(x[1]))
    for key, pids in collisions[:50]:
        print(" ", repr(key), "->", _safe(pids))
    print(" total name-keys with multiple IDs:", len(collisions))


if __name__ == "__main__":
    main()
