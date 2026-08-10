"""Score every model generation on the same 170-player common set.

Reproduces the paper's model-comparison table: the two manual baselines and the
first XGBoost run come straight out of the benchmark workbook; the later
generations are scored from their prediction CSVs. Files that are missing are
reported as skipped rather than crashing the table, so this stays runnable on a
fresh clone that has only rebuilt part of the pipeline.

Promoted into the package by PRD-0 FR-10 from scripts/_calc_all_model_mae.py.
Scoring logic unchanged; the common-set construction now comes from
`nbafantasy.evaluation.rank_mae`.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from nbafantasy.evaluation.rank_mae import (
    load_benchmark_sheet,
    load_common_set,
    rank_from_total,
    score_ranks,
    total_fantasy,
)
from nbafantasy.paths import DATA_PROCESSED

# (filename, label, how to obtain a rank column)
#   "rank"       - the CSV already has one
#   "components" - derive from pred_games_played * pred_minutes_per_game * pred_fantasy_pts_per_minute
#   "posthoc"    - the CSV carries both before- and after-adjustment columns; score both
PREDICTION_FILES: list[tuple[str, str, str]] = [
    ("model_predictions_2024.csv", "XGBoost legacy — raw components only (early run)", "components"),
    ("xgb_model_predictions_2024-Updated-InjuryFOPC.csv", "XGBoost Updated-InjuryFOPC — raw components", "components"),
    ("rf_model_predictions_2024.csv", "Random Forest — full feature set (in-model FOPC)", "components"),
    ("xgb_model_predictions_2024-posthoc-injury.csv", "XGBoost", "posthoc"),
    ("xgb_model_predictions_2024-NEW.csv", "XGBoost 2024-NEW (intermediate)", "rank"),
    ("xgb_model_predictions_2024.csv", "XGBoost 2024 canonical — in-model FOPC + residual head", "rank"),
    ("rf_posthoc_predictions_2024.csv", "Random Forest — POST-HOC injury injection (paper best)", "rank"),
    ("vanilla_rf_predictions_2024.csv", "Vanilla RF (lags only, no FOPC, no residual head)", "rank"),
    ("vanilla_xgb_predictions_2024.csv", "Vanilla XGBoost (lags only, no FOPC, no residual head)", "rank"),
]

# Benchmark-workbook generations: their Abs_Diff column is already the rank error.
WORKBOOK_MODELS = [
    ("Old Projections", "Old Projections (manual baseline)"),
    ("New Projections with FOPC", "New FOPC (manual + FOPC rules)"),
    ("XGBoost Model v2", "XGBoost v2 — first ML run (workbook)"),
]


def _score_workbook(sheet: str, common: set[str]) -> tuple[int, float]:
    df = load_benchmark_sheet(sheet)
    sub = df[df["Player"].isin(common)].copy()
    sub["Abs_Diff"] = pd.to_numeric(sub["Abs_Diff"], errors="coerce")
    return len(sub), round(float(sub["Abs_Diff"].mean()), 2)


def _score_file(
    path: Path,
    label: str,
    kind: str,
    common: set[str],
    actual_ranks: dict[str, float],
) -> list[tuple[str, int, float]]:
    df = pd.read_csv(path)

    if kind == "rank":
        mae, n = score_ranks(df, "rank", common, actual_ranks)
        return [(label, n, mae)]

    if kind == "components":
        df["computed_rank"] = rank_from_total(total_fantasy(df))
        mae, n = score_ranks(df, "computed_rank", common, actual_ranks)
        return [(label, n, mae)]

    # posthoc: the same file holds pre- and post-adjustment predictions
    before = (
        df["pred_games_played_before_injury"]
        * df["pred_minutes_per_game_before_injury"]
        * df["pred_fantasy_pts_per_minute_before_injury"]
    )
    df["rank_before"] = rank_from_total(before)
    df["rank_after"] = rank_from_total(df["pred_total_fantasy"])
    rows = []
    for rank_col, suffix in (
        ("rank_before", " — BEFORE injury adjustment (in-model)"),
        ("rank_after", " — AFTER injury adjustment (post-hoc)"),
    ):
        mae, n = score_ranks(df, rank_col, common, actual_ranks)
        rows.append((label + suffix, n, mae))
    return rows


def build_table(processed_dir: Path | None = None) -> tuple[list[tuple[str, int, float]], list[str]]:
    """Return ``(rows, skipped_filenames)`` sorted best-MAE-first."""
    processed = processed_dir or DATA_PROCESSED
    common, actual_ranks = load_common_set()

    rows: list[tuple[str, int, float]] = []
    for sheet, label in WORKBOOK_MODELS:
        n, mae = _score_workbook(sheet, common)
        rows.append((label, n, mae))

    skipped: list[str] = []
    for filename, label, kind in PREDICTION_FILES:
        path = processed / filename
        if not path.exists():
            skipped.append(filename)
            continue
        rows.extend(_score_file(path, label, kind, common, actual_ranks))

    rows.sort(key=lambda r: r[2])
    return rows, skipped


def main(argv: list[str] | None = None) -> None:
    import argparse

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--processed-dir", type=Path, default=None)
    args = p.parse_args(argv)

    common, _ = load_common_set()
    rows, skipped = build_table(args.processed_dir)

    print(f"Common player set: {len(common)} players")
    print("Actual ranks sourced from: Old Projections sheet (2023-24 season)\n")
    print(f"{'MAE':>6}  {'n':>4}  Model")
    print("-" * 78)
    for label, n, mae in rows:
        print(f"{mae:6.2f}  {n:4d}  {label}")

    if skipped:
        print(f"\nSkipped {len(skipped)} prediction file(s) not present:")
        for name in skipped:
            print(f"  - {name}")


if __name__ == "__main__":
    main()
