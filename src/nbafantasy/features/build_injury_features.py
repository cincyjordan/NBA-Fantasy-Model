"""
Build Rotowire + NBA injury status features for modeling.

Pipeline order (with other FOPC modules): injury features → age FOPC → role FOPC → nbafantasy.modeling.build_dataset.

No wall-clock-relative dates: all "recent" windows use an explicit snapshot_date.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def map_player_ids(rotowire_df: pd.DataFrame, game_level_df: pd.DataFrame) -> pd.DataFrame:
    """Map player names in Rotowire to PLAYER_IDs from game-level dataset."""
    player_mapping = game_level_df[["PLAYER_ID", "PLAYER_NAME"]].drop_duplicates()
    merged = rotowire_df.merge(
        player_mapping, left_on="player_name", right_on="PLAYER_NAME", how="left"
    )
    return merged


def aggregate_rotowire_features(
    rotowire_df: pd.DataFrame, snapshot_date: str, season: int
) -> pd.DataFrame:
    """
    Aggregate Rotowire injury reports into season-level features per player.

    Uses only ``snapshot_date`` for recency windows (never ``pd.to_datetime("today")`` or wall clock),
    so features are invariant to when the script runs.
    """
    snap = pd.to_datetime(snapshot_date)
    if "season" not in rotowire_df.columns:
        rotowire_df = rotowire_df.copy()
        rotowire_df["season"] = season

    def _num_recent(series: pd.Series) -> int:
        dt = pd.to_datetime(series, errors="coerce")
        return int((snap - dt).dt.days.le(30).sum())

    agg = rotowire_df.groupby(["PLAYER_ID", "season"]).agg(
        total_severity_score=("severity_score", "sum"),
        num_injuries=("severity_score", "count"),
        num_surgeries=("injury_type", lambda x: (x == "surgery").sum()),
        num_recent_injuries=("report_date", _num_recent),
    ).reset_index()
    agg["season"] = season
    return agg


def process_nbainjuries(
    nbainjuries_df: pd.DataFrame,
    game_level_df: pd.DataFrame,
    snapshot_date: str,
    season: int,
) -> pd.DataFrame:
    """Map NBA injuries to PLAYER_IDs; horizons use ``snapshot_date`` only (no implicit today)."""
    snap = pd.to_datetime(snapshot_date)
    player_mapping = game_level_df[["PLAYER_ID", "PLAYER_NAME"]].drop_duplicates()
    merged = nbainjuries_df.merge(
        player_mapping, left_on="player", right_on="PLAYER_NAME", how="left"
    )

    merged["is_injured"] = merged["status"].apply(
        lambda x: 1 if str(x).lower() not in ["healthy", "active"] else 0
    )
    exp = pd.to_datetime(merged["expected_return"], errors="coerce")
    merged["expected_return_days"] = (exp - snap).dt.days
    merged["expected_return_days"] = merged["expected_return_days"].fillna(-1)
    merged["season"] = season

    injury_features = (
        merged.groupby(["PLAYER_ID", "season"], as_index=False)
        .agg(
            is_injured=("is_injured", "max"),
            expected_return_days=("expected_return_days", "mean"),
        )
    )
    return injury_features


def build_injury_features(
    rotowire_csv: str | Path,
    nbainjuries_csv: str | Path,
    game_level_csv: str | Path,
    output_csv: str | Path,
    snapshot_date: str,
    season: int,
) -> None:
    """
    Build per-player injury features CSV.

    snapshot_date: YYYY-MM-DD — all relative dates (recent injuries, return horizon) use this, not wall clock.
    season: NBA season key aligned with Rotowire aggregates (e.g. end year or league season id as in source data).
    """
    rotowire_df = pd.read_csv(rotowire_csv)
    nbainjuries_df = pd.read_csv(nbainjuries_csv)
    game_level_df = pd.read_csv(game_level_csv)

    rotowire_df = map_player_ids(rotowire_df, game_level_df)

    rotowire_features = aggregate_rotowire_features(rotowire_df, snapshot_date, season)
    nbainjuries_features = process_nbainjuries(
        nbainjuries_df, game_level_df, snapshot_date, season
    )

    merged_features = rotowire_features.merge(
        nbainjuries_features,
        on=["PLAYER_ID", "season"],
        how="outer",
        suffixes=("_rw", "_nba"),
    )

    # Resolve duplicate column names from outer merge
    for col in ("is_injured", "expected_return_days"):
        rw, nba = f"{col}_rw", f"{col}_nba"
        if rw in merged_features.columns and nba in merged_features.columns:
            merged_features[col] = merged_features[nba].combine_first(merged_features[rw])
            merged_features.drop(columns=[rw, nba], inplace=True, errors="ignore")
        elif rw in merged_features.columns:
            merged_features.rename(columns={rw: col}, inplace=True)
        elif nba in merged_features.columns:
            merged_features.rename(columns={nba: col}, inplace=True)

    for c in (
        "total_severity_score",
        "num_injuries",
        "num_surgeries",
        "num_recent_injuries",
        "is_injured",
        "expected_return_days",
    ):
        if c not in merged_features.columns:
            merged_features[c] = 0.0 if c != "is_injured" else 0

    merged_features["has_injury_data"] = (
        (merged_features.get("num_injuries", 0).fillna(0) > 0)
        | (merged_features.get("total_severity_score", 0).fillna(0) > 0)
        | (merged_features.get("is_injured", 0).fillna(0) > 0)
    ).astype(int)

    merged_features.fillna(0, inplace=True)

    out = Path(output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    merged_features.to_csv(out, index=False)
    print(f"Saved injury features to {out}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 7:
        raise ValueError(
            "Usage: python build_injury_features.py "
            "<rotowire_csv> <nbainjuries_csv> <game_level_csv> <output_csv> "
            "<snapshot_date:YYYY-MM-DD> <season:int>"
        )
    _rot, _nba, _gl, _out, _snap, _seas = (
        sys.argv[1],
        sys.argv[2],
        sys.argv[3],
        sys.argv[4],
        sys.argv[5],
        int(sys.argv[6]),
    )
    pd.to_datetime(_snap)  # validate format
    build_injury_features(_rot, _nba, _gl, _out, _snap, _seas)
