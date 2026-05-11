"""
Track NBA player movement across seasons from historical player-season rows.

Movement is inferred only from team changes between consecutive seasons (no scraping).

Inputs:
  - A CSV with columns: player_id, player_name, season, team, minutes, usage, fga, fta, tov
    (player_id optional — if missing, player_name is used as a stable string id; not NBA IDs.)
  - Or --from-roster-roles to merge all data/processed/roster_roles_players_*.csv
    (season taken from filename; PLAYER_ID from file).

Outputs (default: data/processed/):
  - player_movement.csv
  - team_movement_summary.csv
  - roster_comparison_latest_vs_target.csv (when --compare-target-season is set)

Run:
  python src/analysis/player_movement.py --from-roster-roles
  python src/analysis/player_movement.py --from-roster-roles --compare-target-season 2024
  python src/analysis/player_movement.py --input path/to/players.csv
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[2]
PROCESSED = BASE / "data" / "processed"
RAW_DATA = BASE / "data" / "raw"

_ANALYSIS_DIR = Path(__file__).resolve().parent
if str(_ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(_ANALYSIS_DIR))
from nba_roster_source import (
    DEFAULT_OPENING_WINDOW_GAMES,
    expected_nba_team_count,
    get_opening_day_roster,
    load_processed_season_roster,
)
from offseason_enrichment import enrich_player_movement_bridge

CORE_COLS = {"player_name", "season", "team", "minutes", "usage", "fga", "fta", "tov"}


def _ensure_player_id(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "player_id" not in out.columns:
        if "PLAYER_ID" in out.columns:
            out["player_id"] = out["PLAYER_ID"]
        else:
            out["player_id"] = out["player_name"].astype(str)
    out["player_id"] = pd.to_numeric(out["player_id"], errors="coerce")
    if out["player_id"].isna().all():
        out["player_id"] = out["player_name"].astype(str)
    else:
        out["player_id"] = out["player_id"].fillna(out["player_name"].astype(str))
    return out


def get_rosters(season: str, processed_dir: Path | None = None) -> pd.DataFrame:
    """
    Legacy: load roster_roles_players_{season}.csv from processed data only.

    For live or cached NBA.com rosters, use get_nba_roster_from_source() instead.
    """
    processed_dir = processed_dir or PROCESSED
    path = processed_dir / f"roster_roles_players_{season}.csv"
    if not path.exists():
        return pd.DataFrame(
            columns=[
                "player_id",
                "player_name",
                "team",
                "season",
                "minutes",
                "usage",
                "fga",
                "fta",
                "tov",
            ]
        )
    df = pd.read_csv(path)
    df = _ensure_player_id(df)
    if "player_name" not in df.columns and "PLAYER_NAME" in df.columns:
        df = df.rename(columns={"PLAYER_NAME": "player_name"})
    df["season"] = int(season)
    for c in ("minutes", "usage", "fga", "fta", "tov"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    keep = [
        c
        for c in (
            "player_id",
            "player_name",
            "team",
            "season",
            "minutes",
            "usage",
            "fga",
            "fta",
            "tov",
        )
        if c in df.columns
    ]
    return df[keep].dropna(subset=["team"])


def compare_roster_seasons(
    latest_season: str,
    target_season: str,
    processed_dir: Path | None = None,
    raw_dir: Path | None = None,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Compare roster membership by team between two seasons.

    Loads both rosters via get_nba_roster_from_source() (cache data/raw/rosters_{season}.csv,
    then NBA.com API, then processed roster_roles fallback).

    Per team (union of teams appearing in either roster):
    - left_players: on latest roster for team T, not on target roster for team T
    - joined_players: on target roster for team T, not on latest roster for team T
    - stayed_players: on both for team T

    target_roster_available=0 when the target season roster is empty after all sources.
    """
    processed_dir = processed_dir or PROCESSED
    raw_dir = raw_dir or RAW_DATA
    latest = get_nba_roster_from_source(
        str(latest_season),
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        force_refresh=force_refresh,
    )
    target = get_nba_roster_from_source(
        str(target_season),
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        force_refresh=force_refresh,
    )
    target_ok = len(target) > 0

    def names_by_team(frame: pd.DataFrame) -> dict[str, set]:
        if frame.empty:
            return {}
        out: dict[str, set] = {}
        for _, r in frame.iterrows():
            pid = str(r["player_id"]).strip()
            t = str(r["team"]).strip()
            out.setdefault(t, set()).add((pid, str(r["player_name"])))
        return out

    if not target_ok:
        teams = sorted(latest["team"].dropna().unique()) if len(latest) else []
        rows = []
        for team in teams:
            pl = latest.loc[latest["team"] == team]
            names = ";".join(pl["player_name"].astype(str).tolist())
            rows.append(
                {
                    "latest_season": int(latest_season),
                    "target_season": int(target_season),
                    "team": team,
                    "target_roster_available": 0,
                    "stayed_players": "",
                    "joined_players": "",
                    "left_players": names,
                    "n_stayed": 0,
                    "n_joined": 0,
                    "n_left": len(pl),
                }
            )
        return pd.DataFrame(rows)

    L = names_by_team(latest)
    T = names_by_team(target)
    all_teams = sorted(set(L.keys()) | set(T.keys()))
    rows = []
    for team in all_teams:
        set_l = L.get(team, set())
        set_t = T.get(team, set())
        pids_l = {x[0] for x in set_l}
        pids_t = {x[0] for x in set_t}
        stayed = set_l & set_t
        left = set_l - set_t
        joined = set_t - set_l

        def fmt(s: set) -> str:
            return ";".join(sorted(name for _, name in s))

        rows.append(
            {
                "latest_season": int(latest_season),
                "target_season": int(target_season),
                "team": team,
                "target_roster_available": 1,
                "stayed_players": fmt(stayed),
                "joined_players": fmt(joined),
                "left_players": fmt(left),
                "n_stayed": len(stayed),
                "n_joined": len(joined),
                "n_left": len(left),
            }
        )
    return pd.DataFrame(rows).sort_values("team")


def load_from_roster_roles(processed_dir: Path) -> pd.DataFrame:
    """Load and stack roster_roles_players_{year}.csv; season from filename."""
    frames = []
    for path in sorted(processed_dir.glob("roster_roles_players_*.csv")):
        m = re.search(r"roster_roles_players_(\d{4})\.csv$", path.name)
        if not m:
            continue
        season = int(m.group(1))
        df = pd.read_csv(path)
        df["season"] = season
        frames.append(df)
    if not frames:
        raise FileNotFoundError(
            f"No roster_roles_players_*.csv in {processed_dir} — run roster_roles.py first."
        )
    out = pd.concat(frames, ignore_index=True)
    if "player_name" not in out.columns and "PLAYER_NAME" in out.columns:
        out = out.rename(columns={"PLAYER_NAME": "player_name"})
    return _ensure_player_id(out)


def collapse_player_season(df: pd.DataFrame) -> pd.DataFrame:
    """
    One row per (player_id, season). If multiple teams (trades), use team with
    max minutes; aggregate minutes/fga/fta/tov; usage = minutes-weighted average.
    """
    need = [
        "player_id",
        "player_name",
        "season",
        "team",
        "minutes",
        "usage",
        "fga",
        "fta",
        "tov",
    ]
    for c in need:
        if c not in df.columns:
            raise ValueError(f"Missing column: {c}")

    df = df.copy()
    df["_uxm"] = df["usage"] * df["minutes"]
    agg = df.groupby(["player_id", "season"], as_index=False).agg(
        minutes=("minutes", "sum"),
        _uxm=("_uxm", "sum"),
        fga=("fga", "sum"),
        fta=("fta", "sum"),
        tov=("tov", "sum"),
    )
    agg["usage"] = np.where(
        agg["minutes"] > 0,
        agg["_uxm"] / agg["minutes"],
        np.nan,
    )
    agg = agg.drop(columns=["_uxm"])
    idx = df.groupby(["player_id", "season"])["minutes"].idxmax()
    pick = df.loc[idx, ["player_id", "season", "team", "player_name"]].reset_index(
        drop=True
    )
    return pick.merge(agg, on=["player_id", "season"], how="left")


def build_player_movement(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = _ensure_player_id(df)
    df["season"] = pd.to_numeric(df["season"], errors="coerce").astype("Int64")
    for c in ("minutes", "usage", "fga", "fta", "tov"):
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=["player_name", "season", "team"])
    df = collapse_player_season(df)
    df = df.sort_values(["player_id", "season"]).reset_index(drop=True)

    g = df.groupby("player_id", group_keys=False)
    df["prev_team"] = g["team"].shift(1)
    df["prev_minutes"] = g["minutes"].shift(1)
    df["prev_usage"] = g["usage"].shift(1)
    df["prev_season"] = g["season"].shift(1)

    first = df.groupby("player_id").head(1).index
    df["no_prior_data"] = df.index.isin(first).astype(int)

    df["movement_type"] = np.where(
        df["team"].isna(),
        "Left League",
        np.where(
            df["no_prior_data"] == 1,
            pd.NA,
            np.where(df["team"] != df["prev_team"], "Team Change", "Stayed"),
        ),
    )
    df["movement_flag"] = (
        df["prev_team"].notna()
        & df["team"].notna()
        & (df["team"] != df["prev_team"])
    ).astype(int)
    df.loc[df["no_prior_data"] == 1, "movement_flag"] = 0
    df.loc[df["movement_type"] == "Left League", "movement_flag"] = 1

    global_max_season = int(df["season"].max())
    append_rows = []
    for pid, grp in df.groupby("player_id"):
        last = grp.sort_values("season").iloc[-1]
        if pd.isna(last["team"]):
            continue
        if int(last["season"]) < global_max_season:
            append_rows.append(
                {
                    "player_id": pid,
                    "player_name": last["player_name"],
                    "season": global_max_season,
                    "team": np.nan,
                    "minutes": np.nan,
                    "usage": np.nan,
                    "fga": np.nan,
                    "fta": np.nan,
                    "tov": np.nan,
                    "prev_team": last["team"],
                    "prev_minutes": last["minutes"],
                    "prev_usage": last["usage"],
                    "prev_season": last["season"],
                    "no_prior_data": 0,
                    "movement_flag": 1,
                    "movement_type": "Left League",
                }
            )

    if append_rows:
        df = pd.concat([df, pd.DataFrame(append_rows)], ignore_index=True)
        df = df.sort_values(["player_id", "season"]).reset_index(drop=True)

    return df


def build_team_summary(player_df: pd.DataFrame) -> pd.DataFrame:
    """
    Per (team, season): incoming, outgoing, vacated minutes/usage.

    Incoming includes players with no_prior_data==1 (first season in panel).
    """
    rows = []
    teams = sorted(player_df["team"].dropna().unique())
    seasons = sorted(player_df["season"].dropna().unique())

    for season in seasons:
        for team in teams:
            inc_mask = (player_df["season"] == season) & (player_df["team"] == team)
            inc_mask = inc_mask & (
                player_df["prev_team"].isna() | (player_df["prev_team"] != team)
            )
            incoming = player_df.loc[inc_mask, "player_name"].tolist()

            out_mask = (player_df["season"] == season) & (player_df["prev_team"] == team)
            out_mask = out_mask & (
                player_df["team"].isna() | (player_df["team"] != team)
            )
            out_sub = player_df.loc[out_mask]
            outgoing = out_sub["player_name"].tolist()
            vacated_minutes = out_sub["prev_minutes"].sum(skipna=True)
            vacated_usage = out_sub["prev_usage"].sum(skipna=True)

            rows.append(
                {
                    "team": team,
                    "season": int(season),
                    "incoming_players": ";".join(incoming),
                    "n_incoming": len(incoming),
                    "outgoing_players": ";".join(outgoing),
                    "n_outgoing": len(outgoing),
                    "vacated_minutes": vacated_minutes,
                    "vacated_usage": vacated_usage,
                }
            )

    return pd.DataFrame(rows).sort_values(["team", "season"])


def discover_latest_season(
    processed_dir: Path,
    raw_dir: Path | None = None,
) -> str | None:
    """Max season suffix from roster_roles_players_*.csv, else season_level_dataset_*.csv."""
    _ = raw_dir
    years: list[int] = []
    for p in processed_dir.glob("roster_roles_players_*.csv"):
        m = re.search(r"roster_roles_players_(\d{4})\.csv$", p.name)
        if m:
            years.append(int(m.group(1)))
    if years:
        return str(max(years))
    for p in processed_dir.glob("season_level_dataset_*.csv"):
        m = re.search(r"season_level_dataset_(\d{4})\.csv$", p.name)
        if m:
            years.append(int(m.group(1)))
    return str(max(years)) if years else None


def main():
    ap = argparse.ArgumentParser(description="Player / team movement across seasons")
    ap.add_argument(
        "--input",
        type=Path,
        default=None,
        help="CSV with player_name, season, team, minutes, usage, fga, fta, tov (+ optional player_id)",
    )
    ap.add_argument(
        "--from-roster-roles",
        action="store_true",
        help=f"Build from {PROCESSED}/roster_roles_players_*.csv",
    )
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=PROCESSED,
        help="Directory for output CSVs",
    )
    ap.add_argument(
        "--compare-target-season",
        type=str,
        default=None,
        metavar="YEAR",
        help="Target season suffix for opening-day roster, e.g. 2025 -> 2024-25 season opening night",
    )
    ap.add_argument(
        "--latest-season",
        type=str,
        default=None,
        help="Prior observed season suffix from roster_roles_players_{YEAR}.csv (default: max roster_roles year)",
    )
    ap.add_argument(
        "--force-refresh-rosters",
        action="store_true",
        help="Ignore opening-day cache and re-fetch opening approximation for target season",
    )
    ap.add_argument(
        "--opening-window-games",
        type=int,
        default=DEFAULT_OPENING_WINDOW_GAMES,
        metavar="N",
        help="Regular-season games per team to union in opening roster approx (default: 3)",
    )
    ap.add_argument(
        "--raw-data-dir",
        type=Path,
        default=RAW_DATA,
        help="Directory for opening_day_rosters_{season}.csv cache",
    )
    args = ap.parse_args()

    if args.from_roster_roles:
        df = load_from_roster_roles(PROCESSED)
    elif args.input:
        df = pd.read_csv(args.input)
        df = _ensure_player_id(df)
    else:
        ap.error("Provide --input FILE.csv or --from-roster-roles")

    missing = CORE_COLS - set(df.columns)
    if missing:
        raise ValueError(f"Input missing columns: {missing}")

    use_cols = list(CORE_COLS | {"player_id"})
    player_df = build_player_movement(df[use_cols])
    team_df = build_team_summary(player_df)

    col_order = [
        "player_id",
        "player_name",
        "season",
        "team",
        "prev_team",
        "no_prior_data",
        "movement_flag",
        "movement_type",
        "minutes",
        "usage",
        "fga",
        "fta",
        "tov",
        "prev_minutes",
        "prev_usage",
        "prev_season",
    ]
    player_df = player_df[[c for c in col_order if c in player_df.columns]]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    p_path = args.output_dir / "player_movement.csv"
    t_path = args.output_dir / "team_movement_summary.csv"
    player_df.to_csv(p_path, index=False)
    team_df.to_csv(t_path, index=False)
    print(f"Wrote {len(player_df)} rows -> {p_path}")
    print(f"Wrote {len(team_df)} rows -> {t_path}")

    if args.compare_target_season:
        latest = args.latest_season or discover_latest_season(
            PROCESSED, raw_dir=args.raw_data_dir
        )
        if not latest:
            print(
                "No roster_roles_players_*.csv (or season_level_dataset fallback); "
                "pass --latest-season explicitly."
            )
        else:
            cmp_df = compare_roster_seasons(
                latest,
                args.compare_target_season.strip(),
                processed_dir=PROCESSED,
                raw_dir=args.raw_data_dir,
                force_refresh=args.force_refresh_rosters,
                opening_window_games=args.opening_window_games,
            )
            c_path = args.output_dir / "roster_comparison_latest_vs_target.csv"
            cmp_df.to_csv(c_path, index=False)
            print(
                f"Wrote roster comparison latest={latest} vs target={args.compare_target_season} -> {c_path}"
            )
            prev_snap = load_processed_season_roster(latest, PROCESSED)
            tgt_open = get_opening_day_roster(
                args.compare_target_season.strip(),
                raw_dir=args.raw_data_dir,
                force_refresh=args.force_refresh_rosters,
                opening_window_games=args.opening_window_games,
            )
            n_need = expected_nba_team_count()
            t_inc = (
                len(tgt_open) > 0
                and tgt_open["team"].astype(str).str.upper().nunique() < n_need
            )
            bridge = build_offseason_player_movement_bridge(
                prev_snap,
                tgt_open,
                latest,
                args.compare_target_season.strip(),
                target_roster_incomplete=t_inc,
            )
            prev_full = get_rosters(str(latest), PROCESSED)
            bridge = enrich_player_movement_bridge(
                bridge,
                prev_full,
                processed_dir=PROCESSED,
                latest_season=str(latest),
                target_season=args.compare_target_season.strip(),
            )
            b_path = args.output_dir / "player_movement_season_bridge.csv"
            bridge.to_csv(b_path, index=False)
            print(f"Wrote offseason player bridge ({len(bridge)} players) -> {b_path}")


if __name__ == "__main__":
    main()
