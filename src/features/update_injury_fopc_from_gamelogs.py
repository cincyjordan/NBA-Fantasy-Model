"""
Update FOPC injury tables with PLAYER_ID (from game_level_dataset CSVs) and refine
probabilities using observed game-log data for active players only.

Run from project root or with correct paths. Writes to data/processed/.
"""

import re
from pathlib import Path
import pandas as pd
import numpy as np

# Ensure we can import injury_fopc_rules when run as script from project root
import sys
from pathlib import Path as _P
_script_dir = _P(__file__).resolve().parent
if str(_script_dir) not in sys.path:
    sys.path.insert(0, str(_script_dir))

from injury_fopc_rules import (
    load_injury_facts,
    add_rule_probabilities_to_facts,
    build_player_id_mapping,
    add_player_ids_to_facts,
)


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _injury_season_end_year(date_series: pd.Series) -> pd.Series:
    """NBA season end year for a date: Oct–Jun -> next calendar year; Jul–Sep -> current year."""
    dt = pd.to_datetime(date_series)
    return np.where(dt.dt.month >= 10, dt.dt.year + 1, dt.dt.year)


def load_game_logs_by_season(processed_dir: Path) -> dict[int, pd.DataFrame]:
    """Load each game_level_dataset_YYYY.csv; key = season end year (e.g. 2019 for 2018-19)."""
    out = {}
    for path in sorted(processed_dir.glob("game_level_dataset_*.csv")):
        try:
            year = int(re.search(r"(\d{4})\.csv$", path.name).group(1))
        except (AttributeError, ValueError):
            continue
        df = pd.read_csv(path)
        df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"], errors="coerce")
        df = df.dropna(subset=["GAME_DATE"])
        if "PLAYER_ID" not in df.columns and "Player_ID" in df.columns:
            df = df.rename(columns={"Player_ID": "PLAYER_ID"})
        out[year] = df
    return out


def compute_observed_impact(
    player_id: int,
    placement_date: pd.Timestamp,
    games_df: pd.DataFrame,
    pre_games: int = 5,
    post_games: int = 10,
) -> dict | None:
    """
    For one injury event: compute games_missed, observed production drop, minutes cut.
    games_df = this player's games for the season (sorted by GAME_DATE).
    Returns None if insufficient data.
    """
    if games_df.empty or len(games_df) < 2:
        return None
    games_df = games_df.sort_values("GAME_DATE").reset_index(drop=True)
    before = games_df[games_df["GAME_DATE"] < placement_date]
    after = games_df[games_df["GAME_DATE"] > placement_date]
    if before.empty or after.empty:
        return None
    last_before = before["GAME_DATE"].max()
    first_after = after["GAME_DATE"].min()
    # Games missed = number of this player's game dates between last_before and first_after (exclusive)
    games_missed = len(games_df[(games_df["GAME_DATE"] > last_before) & (games_df["GAME_DATE"] < first_after)])
    # Pre-injury baseline: last pre_games games before placement
    pre_slice = before.tail(pre_games)
    if pre_slice.empty:
        return None
    baseline_fp = pre_slice["fantasy_points"].mean()
    baseline_min = pre_slice["MIN"].mean()
    if baseline_min == 0:
        baseline_min = 1
    # Post-return: first post_games games after return
    post_slice = after.head(post_games)
    post_fp = post_slice["fantasy_points"].mean()
    post_min = post_slice["MIN"].mean()
    # Observed drop ratios (0 = no drop, 1 = full drop)
    obs_production_drop = 1 - (post_fp / baseline_fp) if baseline_fp > 0 else 0
    obs_minutes_cut = 1 - (post_min / baseline_min) if baseline_min > 0 else 0
    obs_production_drop = max(0, min(1, obs_production_drop))
    obs_minutes_cut = max(0, min(1, obs_minutes_cut))
    return {
        "games_missed": games_missed,
        "obs_production_drop": obs_production_drop,
        "obs_minutes_cut": obs_minutes_cut,
        "baseline_fp": baseline_fp,
        "post_fp": post_fp,
        "baseline_min": baseline_min,
        "post_min": post_min,
    }


def update_facts_with_observed(
    facts_df: pd.DataFrame,
    logs_by_season: dict[int, pd.DataFrame],
    blend_rule_weight: float = 0.4,
) -> pd.DataFrame:
    """
    For rows with non-null PLAYER_ID, compute observed impact from game logs and blend
    with rule-based P_* (only for active players).
    """
    out = facts_df.copy()
    out["games_missed_observed"] = np.nan
    out["obs_production_drop"] = np.nan
    out["obs_minutes_cut"] = np.nan
    out["P_production_drop_updated"] = out["P_production_drop"].astype(float)
    out["P_minutes_cut_updated"] = out["P_minutes_cut"].astype(float)
    out["P_extra_miss_updated"] = out["P_extra_miss"].astype(float)

    for idx, row in out.iterrows():
        pid = row.get("PLAYER_ID")
        if pd.isna(pid) or pid is None:
            continue
        placement = pd.to_datetime(row["date"])
        season_year = _injury_season_end_year(pd.Series([placement]))[0]
        if season_year not in logs_by_season:
            continue
        season_logs = logs_by_season[season_year]
        player_games = season_logs[season_logs["PLAYER_ID"] == pid]
        if player_games.empty:
            continue
        obs = compute_observed_impact(pid, placement, player_games)
        if obs is None:
            continue
        out.loc[idx, "games_missed_observed"] = obs["games_missed"]
        out.loc[idx, "obs_production_drop"] = obs["obs_production_drop"]
        out.loc[idx, "obs_minutes_cut"] = obs["obs_minutes_cut"]
        # Blend rule-based with observed (only for active players with valid obs)
        rw = blend_rule_weight
        out.loc[idx, "P_production_drop_updated"] = rw * row["P_production_drop"] + (1 - rw) * obs["obs_production_drop"]
        out.loc[idx, "P_minutes_cut_updated"] = rw * row["P_minutes_cut"] + (1 - rw) * obs["obs_minutes_cut"]
        # P_extra_miss: use games_missed as proxy (normalize to [0,1] e.g. cap at 20 games)
        miss_proxy = min(1.0, obs["games_missed"] / 20.0)
        out.loc[idx, "P_extra_miss_updated"] = rw * row["P_extra_miss"] + (1 - rw) * miss_proxy

    return out


def main(
    injury_csv: Path | None = None,
    processed_dir: Path | None = None,
    blend_rule_weight: float = 0.4,
):
    root = _project_root()
    injury_csv = injury_csv or root / "nba_injuries_2018_2023.csv"
    processed_dir = processed_dir or root / "data" / "processed"

    if not injury_csv.exists():
        raise FileNotFoundError(f"Injury CSV not found: {injury_csv}")
    if not processed_dir.exists():
        raise FileNotFoundError(f"Processed dir not found: {processed_dir}")

    print("Loading injury facts and applying rule-based probabilities...")
    facts = load_injury_facts(injury_csv)
    facts = add_rule_probabilities_to_facts(facts)

    print("Building PLAYER_ID mapping from game_level_dataset_*.csv...")
    mapping = build_player_id_mapping(processed_dir)
    print(f"  Found {len(mapping)} unique players in game logs.")
    facts = add_player_ids_to_facts(facts, mapping)
    n_matched = facts["PLAYER_ID"].notna().sum()
    print(f"  Matched {n_matched} / {len(facts)} injury events to PLAYER_ID (active players).")

    print("Loading game logs by season...")
    logs_by_season = load_game_logs_by_season(processed_dir)
    print(f"  Loaded {len(logs_by_season)} seasons: {sorted(logs_by_season.keys())}")

    print("Updating probabilities from observed game-log impact (active players only)...")
    facts = update_facts_with_observed(facts, logs_by_season, blend_rule_weight=blend_rule_weight)

    # Use updated P_* for downstream (keep original columns for comparison)
    facts["P_production_drop"] = facts["P_production_drop_updated"]
    facts["P_minutes_cut"] = facts["P_minutes_cut_updated"]
    facts["P_extra_miss"] = facts["P_extra_miss_updated"]
    facts = facts.drop(columns=["P_production_drop_updated", "P_minutes_cut_updated", "P_extra_miss_updated"], errors="ignore")

    # Rebuild per-player features (with PLAYER_ID) from updated facts
    facts["_offseason_surgery_near_camp"] = (
        facts["off_season"] & facts["near_training_camp"] & facts["has_surgery"]
    ).astype(int)
    features = facts.groupby("player").agg(
        PLAYER_ID=("PLAYER_ID", "first"),  # one ID per player
        max_P_production_drop=("P_production_drop", "max"),
        max_P_minutes_cut=("P_minutes_cut", "max"),
        max_P_extra_miss=("P_extra_miss", "max"),
        mean_P_production_drop=("P_production_drop", "mean"),
        mean_P_minutes_cut=("P_minutes_cut", "mean"),
        mean_P_extra_miss=("P_extra_miss", "mean"),
        n_injury_events=("date", "count"),
        n_offseason_surgery_near_camp=("_offseason_surgery_near_camp", "sum"),
    ).reset_index()
    # Drop duplicate PLAYER_ID from groupby (keep one per player)
    features = features[["player", "PLAYER_ID", "max_P_production_drop", "max_P_minutes_cut", "max_P_extra_miss",
                         "mean_P_production_drop", "mean_P_minutes_cut", "mean_P_extra_miss",
                         "n_injury_events", "n_offseason_surgery_near_camp"]]

    # Column order: put PLAYER_ID next to player for easier merge
    id_col = [c for c in facts.columns if c == "PLAYER_ID"]
    other = [c for c in facts.columns if c != "PLAYER_ID"]
    facts = facts[["player"] + id_col + [c for c in other if c != "player"]]

    facts_out = processed_dir / "injury_facts_with_fopc_probabilities.csv"
    features_out = processed_dir / "injury_fopc_features_by_player.csv"
    facts.to_csv(facts_out, index=False)
    features.to_csv(features_out, index=False)

    print("\nSaved to data/processed/:")
    print(f"  {facts_out}")
    print(f"  {features_out}")
    print("  Both tables include PLAYER_ID for merging with game_level_dataset.")


if __name__ == "__main__":
    main()
