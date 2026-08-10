"""
Aggregate game-level datasets to season-level per player.

Reads game_level_dataset_[year].csv files, computes per player per season:
  - games_played: number of games (rows)
  - minutes_per_game: sum(MIN) / games_played
  - fantasy_pts_per_minute: total fantasy_points / total MIN (efficiency when playing)

Outputs season_level_dataset_[year].csv in data/processed.
"""

from pathlib import Path
import pandas as pd


def aggregate_game_level_to_season(game_level_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate game-level data to one row per player per season.

    Uses PLAYER_ID (or Player_ID) and keeps PLAYER_NAME and SEASON_ID from first row.
    """
    id_col = "PLAYER_ID" if "PLAYER_ID" in game_level_df.columns else "Player_ID"
    if id_col not in game_level_df.columns:
        raise ValueError("Need PLAYER_ID or Player_ID in game_level data")

    agg = (
        game_level_df.groupby(id_col, as_index=False)
        .agg(
            games_played=("MIN", "count"),
            total_minutes=("MIN", "sum"),
            total_fantasy_points=("fantasy_points", "sum"),
        )
    )

    agg["minutes_per_game"] = agg["total_minutes"] / agg["games_played"]
    # Fantasy pts per minute: total fantasy / total minutes (avoid div by 0)
    agg["fantasy_pts_per_minute"] = agg["total_fantasy_points"] / agg["total_minutes"].replace(0, float("nan"))

    # Attach PLAYER_NAME and SEASON_ID from first row per player
    name_col = "PLAYER_NAME" if "PLAYER_NAME" in game_level_df.columns else None
    season_col = "SEASON_ID" if "SEASON_ID" in game_level_df.columns else None
    first = game_level_df.groupby(id_col, as_index=False).first()
    if name_col:
        agg["PLAYER_NAME"] = agg[id_col].map(first.set_index(id_col)[name_col])
    if season_col:
        agg["SEASON_ID"] = agg[id_col].map(first.set_index(id_col)[season_col])

    # Reorder columns
    out_cols = [id_col]
    if name_col:
        out_cols.append("PLAYER_NAME")
    if season_col:
        out_cols.append("SEASON_ID")
    out_cols += ["games_played", "minutes_per_game", "fantasy_pts_per_minute", "total_minutes", "total_fantasy_points"]
    return agg[[c for c in out_cols if c in agg.columns]]


def run_aggregation(processed_dir: str | Path) -> list[Path]:
    """
    Find all game_level_dataset_*.csv in processed_dir, aggregate each to season-level, save.
    Returns list of output paths.
    """
    processed_dir = Path(processed_dir)
    if not processed_dir.exists():
        raise FileNotFoundError(f"Processed dir not found: {processed_dir}")

    written = []
    for path in sorted(processed_dir.glob("game_level_dataset_*.csv")):
        # e.g. game_level_dataset_2022.csv -> season 2022
        stem = path.stem
        if stem.startswith("game_level_dataset_"):
            year = stem.replace("game_level_dataset_", "")
        else:
            year = path.stem

        df = pd.read_csv(path)
        season_df = aggregate_game_level_to_season(df)
        out_path = processed_dir / f"season_level_dataset_{year}.csv"
        season_df.to_csv(out_path, index=False)
        written.append(out_path)
        print(f"  {path.name} -> {out_path.name} ({len(season_df)} players)")

    return written


if __name__ == "__main__":
    from nbafantasy.paths import REPO_ROOT as root
    processed_dir = root / "data" / "processed"
    print("Aggregating game-level -> season-level (per player):")
    paths = run_aggregation(processed_dir)
    print(f"Wrote {len(paths)} file(s) to {processed_dir}")
