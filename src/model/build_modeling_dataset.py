"""
Build modeling dataset for Option 2: predict games_played, minutes_per_game, fantasy_pts_per_minute.

Training: weighted average of ALL available prior seasons (more recent = higher weight). Injury = 0.
- Excludes rookies (need at least one prior season).
- Excludes player-seasons with 0 total minutes.

Predict 2024: weighted average of 2019–2023 season stats + 2023 injury FOPC only.
"""

from pathlib import Path
import pandas as pd

# Season files are named by end year: season_level_dataset_2020 = 2019-20 season
SEASON_YEARS = ["2019", "2020", "2021", "2022", "2023"]

# More recent seasons weighted higher: weight = RECENCY_DECAY^(years_ago). 0.7 = strong recency.
RECENCY_DECAY = 0.7

FEATURE_COLS = [
    "games_played_prior",
    "minutes_per_game_prior",
    "fantasy_pts_per_minute_prior",
    "max_P_production_drop",
    "max_P_minutes_cut",
    "max_P_extra_miss",
]

TARGET_COLS = [
    "games_played",
    "minutes_per_game",
    "fantasy_pts_per_minute",
]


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


def build_training_data(processed_dir: Path) -> pd.DataFrame:
    """
    One row per (player, target_season). Features = weighted avg over ALL prior seasons.
    Injury = 0. Exclude rookies and 0-minute seasons.
    """
    seasons = load_all_seasons(processed_dir)
    if not seasons:
        return pd.DataFrame(columns=["PLAYER_ID", "PLAYER_NAME", "target_season"] + FEATURE_COLS + TARGET_COLS)

    rows = []
    year_list = sorted(seasons.keys(), key=int)

    for target_year_str in year_list[1:]:  # 2020, 2021, 2022, 2023
        target_int = int(target_year_str)
        prior_years = [y for y in year_list if int(y) < target_int]

        target_df = seasons[target_year_str]
        for _, row in target_df.iterrows():
            pid = row["PLAYER_ID"]
            prior_vals = weighted_prior_stats(pid, seasons, prior_years, target_int)
            if prior_vals is None:
                continue
            gp_prior, mpg_prior, fppm_prior = prior_vals
            rows.append({
                "PLAYER_ID": pid,
                "PLAYER_NAME": row["PLAYER_NAME"],
                "target_season": target_year_str,
                "games_played_prior": gp_prior,
                "minutes_per_game_prior": mpg_prior,
                "fantasy_pts_per_minute_prior": fppm_prior,
                "max_P_production_drop": 0.0,
                "max_P_minutes_cut": 0.0,
                "max_P_extra_miss": 0.0,
                "games_played": row["games_played"],
                "minutes_per_game": row["minutes_per_game"],
                "fantasy_pts_per_minute": row["fantasy_pts_per_minute"],
            })

    return pd.DataFrame(rows)


def build_predict_2024(processed_dir: Path) -> pd.DataFrame:
    """
    One row per player in 2023. Features = weighted avg over 2019–2023.
    Injury = 2023 FOPC only (single season).
    """
    seasons = load_all_seasons(processed_dir)
    if "2023" not in seasons:
        raise FileNotFoundError("season_level_dataset_2023.csv required for predict 2024")

    target_df = seasons["2023"].copy()
    target_int = 2024  # predicting 2024 season
    prior_years = [y for y in sorted(seasons.keys(), key=int) if int(y) <= 2023]

    gp_list = []
    mpg_list = []
    fppm_list = []
    for _, row in target_df.iterrows():
        prior_vals = weighted_prior_stats(row["PLAYER_ID"], seasons, prior_years, target_int)
        if prior_vals is None:
            # use 2023 only as fallback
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

    injury_path = processed_dir / "injury_fopc_features_by_player.csv"
    if injury_path.exists():
        injury = pd.read_csv(injury_path).dropna(subset=["PLAYER_ID"])
        injury_sub = injury[["PLAYER_ID", "max_P_production_drop", "max_P_minutes_cut", "max_P_extra_miss"]]
        target_df = target_df.merge(injury_sub, on="PLAYER_ID", how="left")
        target_df["max_P_production_drop"] = target_df["max_P_production_drop"].fillna(0)
        target_df["max_P_minutes_cut"] = target_df["max_P_minutes_cut"].fillna(0)
        target_df["max_P_extra_miss"] = target_df["max_P_extra_miss"].fillna(0)
    else:
        target_df["max_P_production_drop"] = 0
        target_df["max_P_minutes_cut"] = 0
        target_df["max_P_extra_miss"] = 0

    return target_df[["PLAYER_ID", "PLAYER_NAME"] + FEATURE_COLS].copy()


def main():
    root = Path(__file__).resolve().parents[2]
    processed_dir = root / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    train_df = build_training_data(processed_dir)
    train_path = processed_dir / "modeling_training_data.csv"
    train_df.to_csv(train_path, index=False)
    print(f"Training data: {len(train_df)} rows (weighted prior seasons, decay={RECENCY_DECAY}) -> {train_path}")

    predict_df = build_predict_2024(processed_dir)
    predict_path = processed_dir / "modeling_predict_2024.csv"
    predict_df.to_csv(predict_path, index=False)
    print(f"Predict 2024: {len(predict_df)} rows (weighted 2019–2023 + 2023 injury only) -> {predict_path}")


if __name__ == "__main__":
    main()
