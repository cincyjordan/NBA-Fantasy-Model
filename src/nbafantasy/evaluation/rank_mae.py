"""Rank-MAE scoring against the hand-curated benchmark in data/benchmarks/.

Every headline number in the paper is a mean absolute draft-rank error measured
on one fixed cohort: the players that appear in *all three* benchmark sheets
(Old Projections, New Projections with FOPC, XGBoost Model v2). Holding the
cohort fixed is what makes the model generations comparable, so the common-set
construction lives here rather than being re-derived per script.

Promoted into the package by PRD-0 FR-10 from scripts/_calc_common_mae.py and
scripts/_rf_posthoc_test.py, which had two copies of it. Logic unchanged.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from nbafantasy.paths import BENCHMARK_XLSX

SHEET_COLS = ["Player", "Proj_Rank", "Actual_Rank", "Rank_Diff", "Abs_Diff"]

# The three sheets whose intersection defines the cohort (170 players).
COMMON_SET_SHEETS = ("Old Projections", "New Projections with FOPC", "XGBoost Model v2")

# Actual ranks are read from this sheet; all three carry the same 2023-24 truth.
ACTUAL_RANK_SHEET = "Old Projections"


def load_benchmark_sheet(sheet: str, xlsx: Path | None = None) -> pd.DataFrame:
    """One benchmark sheet, header rows skipped and player names stripped."""
    raw = pd.read_excel(xlsx or BENCHMARK_XLSX, sheet_name=sheet, header=None, skiprows=2)
    raw.columns = SHEET_COLS
    raw = raw.dropna(subset=["Player"])
    raw["Player"] = raw["Player"].astype(str).str.strip()
    return raw


def load_common_set(xlsx: Path | None = None) -> tuple[set[str], dict[str, float]]:
    """Return ``(common_players, actual_rank_by_player)``.

    ``XGBoost Model v2`` is additionally filtered to rows that have an actual
    rank, matching the Summary tab of the workbook.
    """
    sheets = {name: load_benchmark_sheet(name, xlsx) for name in COMMON_SET_SHEETS}
    sheets["XGBoost Model v2"] = sheets["XGBoost Model v2"].dropna(subset=["Actual_Rank"])

    common = set.intersection(*(set(df["Player"]) for df in sheets.values()))
    actual_ranks = sheets[ACTUAL_RANK_SHEET].set_index("Player")["Actual_Rank"].to_dict()
    return common, actual_ranks


def score_ranks(
    pred_df: pd.DataFrame,
    rank_col: str,
    common: set[str],
    actual_ranks: dict[str, float],
    *,
    name_col: str = "PLAYER_NAME",
) -> tuple[float, int]:
    """Mean absolute rank error on the common set. Returns ``(mae, n_scored)``."""
    df = pred_df.copy()
    df[name_col] = df[name_col].astype(str).str.strip()
    sub = df[df[name_col].isin(common)].copy()
    sub["actual"] = sub[name_col].map(actual_ranks)
    sub = sub.dropna(subset=["actual"])
    sub["abs_diff"] = (sub[rank_col] - sub["actual"]).abs()
    return round(float(sub["abs_diff"].mean()), 2), len(sub)


def total_fantasy(df: pd.DataFrame) -> pd.Series:
    """GP * MPG * FPM from the three component prediction columns."""
    return (
        df["pred_games_played"]
        * df["pred_minutes_per_game"]
        * df["pred_fantasy_pts_per_minute"]
    )


def rank_from_total(total: pd.Series) -> pd.Series:
    """Draft rank from projected fantasy total: highest total is rank 1."""
    return total.rank(ascending=False, method="min").astype(int)
