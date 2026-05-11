"""
Build modeling dataset for Option 2: predict games_played, minutes_per_game, fantasy_pts_per_minute.

Training: weighted average of ALL available prior seasons (more recent = higher weight).

FOPC (run in order before this script): injury FOPC → age FOPC → role FOPC, writing per-season CSVs.
This module only *reads* those CSVs (see ``_merge_fopc_block``) and merges onto each season slice.

Pipeline execution order: injury FOPC → age FOPC → role FOPC → build_modeling_dataset.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

# Season files are named by end year: season_level_dataset_2020 = 2019-20 season
SEASON_YEARS = ["2019", "2020", "2021", "2022", "2023"]

# More recent seasons weighted higher: weight = RECENCY_DECAY^(years_ago). 0.7 = strong recency.
RECENCY_DECAY = 0.7

PRIOR_COLS = [
    "games_played_prior",
    "minutes_per_game_prior",
    "fantasy_pts_per_minute_prior",
]

# Per module FOPC + injury burden (no summing — XGB learns weights). See conversation spec.
FOPC_FEATURE_COLS = [
    "injury_production_delta",
    "injury_minutes_delta",
    "injury_extra_miss",
    "age_production_delta",
    "age_minutes_delta",
    "mv_prod_delta",
    "mv_mins_delta",
    "days_missed_total",
    "days_missed_max",
    "games_missed_total",
    "games_missed_max",
]

FEATURE_COLS = PRIOR_COLS + FOPC_FEATURE_COLS

MOVEMENT_FEATURE_COLS: list[str] = []
AGE_FOPC_FEATURE_COLS: list[str] = [
    "age_production_delta",
    "age_minutes_delta",
]
ROLE_FOPC_FEATURE_COLS: list[str] = ["mv_prod_delta", "mv_mins_delta"]
INJURY_FOPC_COLS = [
    "injury_production_delta",
    "injury_minutes_delta",
    "injury_extra_miss",
]
FOPC_AGG_COLS = [
    "injury_production_delta",
    "injury_minutes_delta",
    "injury_extra_miss",
    "age_production_delta",
    "age_minutes_delta",
    "mv_prod_delta",
    "mv_mins_delta",
]

TARGET_COLS = [
    "games_played",
    "minutes_per_game",
    "fantasy_pts_per_minute",
]

# Columns expected in each FOPC CSV for modeling subset.
_INJURY_MERGE_COLS = [
    "injury_production_delta",
    "injury_minutes_delta",
    "injury_extra_miss",
    "days_missed_total",
    "days_missed_max",
    "games_missed_total",
    "games_missed_max",
]
_AGE_MERGE_COLS = ["age_production_delta", "age_minutes_delta"]
_ROLE_MERGE_COLS = ["mv_prod_delta", "mv_mins_delta"]


def load_all_seasons(processed_dir: Path) -> dict[str, pd.DataFrame]:
    """Load all season_level_dataset_{year}.csv; filter to total_minutes > 0."""
    out = {}
    for year in SEASON_YEARS:
        path = processed_dir / f"season_level_dataset_{year}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        df = df[df["total_minutes"] > 0].copy()
        df["_season_year"] = year
        out[year] = df
    return out


def weighted_prior_stats(
    player_id: int,
    seasons_dict: dict[str, pd.DataFrame],
    prior_years: list[str],
    target_year: int,
) -> tuple[float, float, float] | None:
    """
    Compute recency-weighted average games_played, minutes_per_game, fantasy_pts_per_minute
    across prior_years for this player. Returns (gp, mpg, fppm) or None if no prior data.
    """
    total_w = 0.0
    w_gp = w_mpg = w_fppm = 0.0
    for y in prior_years:
        df = seasons_dict.get(y)
        if df is None:
            continue
        row = df[df["PLAYER_ID"] == player_id]
        if row.empty:
            continue
        row = row.iloc[0]
        years_ago = target_year - int(y)
        if years_ago <= 0:
            continue
        w = RECENCY_DECAY ** (years_ago - 1)  # most recent prior = 1, then decay
        total_w += w
        w_gp += row["games_played"] * w
        w_mpg += row["minutes_per_game"] * w
        w_fppm += row["fantasy_pts_per_minute"] * w
    if total_w == 0:
        return None
    return (
        w_gp / total_w,
        w_mpg / total_w,
        w_fppm / total_w,
    )


def _load_fopc_csv(
    path: Path,
    required_cols: list[str],
    *,
    filter_season_equal: int | None = None,
    season_col: str = "season",
) -> pd.DataFrame:
    """
    Load a FOPC CSV. Returns empty frame with correct schema if missing or zero rows.

    Missing file, empty file → empty schema (caller fills 0).
    Partial columns → required columns added as 0 before merge.
    If ``filter_season_equal`` is set and ``season_col`` exists, keep only that season
    (avoids bad joins when a file mixes multiple seasons).
    """
    cols = ["PLAYER_ID"] + required_cols
    if not path.exists() or path.stat().st_size == 0:
        warnings.warn(f"FOPC file missing or empty: {path}. Filling with 0.", UserWarning, stacklevel=2)
        return pd.DataFrame(columns=cols)
    df = pd.read_csv(path)
    if len(df) == 0:
        warnings.warn(f"FOPC file has no data rows: {path}. Filling with 0.", UserWarning, stacklevel=2)
        return pd.DataFrame(columns=cols)
    if filter_season_equal is not None and season_col in df.columns:
        sf = pd.to_numeric(df[season_col], errors="coerce")
        df = df[sf == filter_season_equal].copy()
        if len(df) == 0:
            warnings.warn(
                f"No rows in {path} for {season_col}={filter_season_equal}. Filling with 0.",
                UserWarning,
                stacklevel=2,
            )
            return pd.DataFrame(columns=cols)
    for col in required_cols:
        if col not in df.columns:
            df[col] = 0.0
    if "PLAYER_ID" not in df.columns:
        return pd.DataFrame(columns=cols)
    df["PLAYER_ID"] = pd.to_numeric(df["PLAYER_ID"], errors="coerce")
    df = df.dropna(subset=["PLAYER_ID"])
    df["PLAYER_ID"] = df["PLAYER_ID"].astype(int)
    keep = ["PLAYER_ID"] + [c for c in required_cols if c in df.columns]
    return df[keep].copy()


def _merge_fopc_block(
    processed_dir: Path,
    injury_year: int,
    target_season_year: int,
    player_ids: list[int] | np.ndarray,
) -> pd.DataFrame:
    """
    Left-join FOPC CSV outputs onto the season slice player list.

    injury_year: passed to ``injury_fopc_features_{injury_year}.csv`` (e.g. target 2020 → 2019).
    target_season_year: calendar season file year / age / role exports (e.g. 2020).
    """
    base = pd.DataFrame({"PLAYER_ID": np.unique(np.asarray(player_ids, dtype=int))})

    inj = _load_fopc_csv(
        processed_dir / f"injury_fopc_features_{injury_year}.csv",
        _INJURY_MERGE_COLS,
        filter_season_equal=injury_year,
    )
    age = _load_fopc_csv(
        processed_dir / f"age_fopc_features_{target_season_year}.csv",
        _AGE_MERGE_COLS,
        filter_season_equal=target_season_year,
    )
    role_path = processed_dir / f"player_role_fopc_features_{target_season_year}.csv"
    role = _load_fopc_csv(role_path, _ROLE_MERGE_COLS)
    if role_path.exists() and role_path.stat().st_size > 0:
        header = pd.read_csv(role_path, nrows=0).columns.tolist()
        if "target_season" in header:
            rf = pd.read_csv(role_path)
            rf = rf[rf["target_season"] == target_season_year]
            keepc = ["PLAYER_ID"] + [c for c in _ROLE_MERGE_COLS if c in rf.columns]
            role = rf[keepc].drop_duplicates("PLAYER_ID", keep="first")

    m = base.merge(inj, on="PLAYER_ID", how="left")
    m = m.merge(age, on="PLAYER_ID", how="left")
    m = m.merge(role, on="PLAYER_ID", how="left")

    for c in FOPC_FEATURE_COLS:
        if c not in m.columns:
            m[c] = 0.0
        m[c] = pd.to_numeric(m[c], errors="coerce").fillna(0.0)

    return m[["PLAYER_ID"] + FOPC_FEATURE_COLS].copy()


def build_training_data(
    processed_dir: Path,
    raw_dir: Path | None = None,
) -> pd.DataFrame:
    """One row per (player, target_season). Priors + FOPC from pre-built CSVs."""
    seasons = load_all_seasons(processed_dir)
    if not seasons:
        return pd.DataFrame(columns=["PLAYER_ID", "PLAYER_NAME", "target_season"] + FEATURE_COLS + TARGET_COLS)

    rows: list[dict] = []
    year_list = sorted(seasons.keys(), key=int)

    for target_year_str in year_list[1:]:  # 2020, 2021, 2022, 2023
        target_int = int(target_year_str)
        prior_years = [y for y in year_list if int(y) < target_int]
        injury_year = target_int - 1

        target_df = seasons[target_year_str]
        pids = target_df["PLAYER_ID"].astype(int).tolist()
        fopc = _merge_fopc_block(processed_dir, injury_year, target_int, pids)

        chunk: list[dict] = []
        for _, row in target_df.iterrows():
            pid = int(row["PLAYER_ID"])
            prior_vals = weighted_prior_stats(pid, seasons, prior_years, target_int)
            if prior_vals is None:
                continue
            gp_prior, mpg_prior, fppm_prior = prior_vals
            chunk.append(
                {
                    "PLAYER_ID": pid,
                    "PLAYER_NAME": row["PLAYER_NAME"],
                    "target_season": target_year_str,
                    "games_played_prior": gp_prior,
                    "minutes_per_game_prior": mpg_prior,
                    "fantasy_pts_per_minute_prior": fppm_prior,
                    "games_played": row["games_played"],
                    "minutes_per_game": row["minutes_per_game"],
                    "fantasy_pts_per_minute": row["fantasy_pts_per_minute"],
                }
            )
        if not chunk:
            continue
        sub = pd.DataFrame(chunk).merge(fopc, on="PLAYER_ID", how="left")
        for c in FOPC_FEATURE_COLS:
            sub[c] = pd.to_numeric(sub[c], errors="coerce").fillna(0.0)
        rows.extend(sub.to_dict("records"))

    out = pd.DataFrame(rows)
    ordered = ["PLAYER_ID", "PLAYER_NAME", "target_season"] + FEATURE_COLS + TARGET_COLS
    return out[ordered]


def build_predict_2024(
    processed_dir: Path,
    raw_dir: Path | None = None,
) -> pd.DataFrame:
    """
    One row per player in 2023 roster. Priors + FOPC CSVs for target season 2024.
    """
    seasons = load_all_seasons(processed_dir)
    if "2023" not in seasons:
        raise FileNotFoundError("season_level_dataset_2023.csv required for predict 2024")

    target_df = seasons["2023"].copy()
    target_int = 2024
    injury_year = 2023
    prior_years = [y for y in sorted(seasons.keys(), key=int) if int(y) <= 2023]

    gp_list = []
    mpg_list = []
    fppm_list = []
    for _, row in target_df.iterrows():
        prior_vals = weighted_prior_stats(row["PLAYER_ID"], seasons, prior_years, target_int)
        if prior_vals is None:
            gp_list.append(row["games_played"])
            mpg_list.append(row["minutes_per_game"])
            fppm_list.append(row["fantasy_pts_per_minute"])
        else:
            gp_list.append(prior_vals[0])
            mpg_list.append(prior_vals[1])
            fppm_list.append(prior_vals[2])

    target_df["games_played_prior"] = gp_list
    target_df["minutes_per_game_prior"] = mpg_list
    target_df["fantasy_pts_per_minute_prior"] = fppm_list

    pids = target_df["PLAYER_ID"].astype(int).tolist()
    fopc = _merge_fopc_block(processed_dir, injury_year, target_int, pids)
    target_df["PLAYER_ID"] = pd.to_numeric(target_df["PLAYER_ID"], errors="coerce").astype(int)
    target_df = target_df.merge(fopc, on="PLAYER_ID", how="left")
    for c in FOPC_FEATURE_COLS:
        target_df[c] = pd.to_numeric(target_df[c], errors="coerce").fillna(0.0)

    return target_df[["PLAYER_ID", "PLAYER_NAME"] + FEATURE_COLS].copy()


def main():
    root = Path(__file__).resolve().parents[2]
    processed_dir = root / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    train_df = build_training_data(processed_dir)
    train_path = processed_dir / "modeling_training_data.csv"
    train_df.to_csv(train_path, index=False)
    print(f"Training data: {len(train_df)} rows (decay={RECENCY_DECAY}) -> {train_path}")

    predict_df = build_predict_2024(processed_dir)
    predict_path = processed_dir / "modeling_predict_2024.csv"
    predict_df.to_csv(predict_path, index=False)
    print(f"Predict 2024: {len(predict_df)} rows -> {predict_path}")


if __name__ == "__main__":
    main()
