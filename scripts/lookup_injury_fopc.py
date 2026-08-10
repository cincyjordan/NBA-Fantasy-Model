#!/usr/bin/env python3
"""
Show per-event injury FOPC audit rows for a player (notes, surgery, risk level, deltas).

Modeling uses *aggregated* injury_* columns; this script reads event-level files:
  data/processed/injury_fopc_events_{injury_year}.csv

Mapping (same as nbafantasy.modeling.build_dataset):
  target_season 2023 in modeling_training_data -> injury_year 2022 -> injury_fopc_events_2022.csv

Examples:
  python scripts/lookup_injury_fopc.py --player-id 202331 --target-season 2023
  python scripts/lookup_injury_fopc.py --name "Paul George" --target-season 2023
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

_REPO = Path(__file__).resolve().parents[1]
_PROCESSED = _REPO / "data" / "processed"
_MODELING = _PROCESSED / "modeling_training_data.csv"


def _load_events(injury_year: int) -> pd.DataFrame:
    path = _PROCESSED / f"injury_fopc_events_{injury_year}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run:\n"
            f"  python -m nbafantasy.features.injury_fopc_rules data/external/nba_injuries_2018_2023.csv {injury_year}"
        )
    return pd.read_csv(path)


def _resolve_player_id(name: str | None, player_id: int | None) -> int:
    if player_id is not None:
        return int(player_id)
    if not name or not _MODELING.exists():
        raise ValueError("Provide --player-id or --name (and ensure modeling_training_data.csv exists)")
    df = pd.read_csv(_MODELING, usecols=["PLAYER_ID", "PLAYER_NAME"])
    hits = df[df["PLAYER_NAME"].str.contains(name, case=False, na=False)]
    if hits.empty:
        raise ValueError(f"No player matching name {name!r}")
    if hits["PLAYER_ID"].nunique() > 1:
        print("Multiple matches:")
        print(hits.drop_duplicates().to_string(index=False))
        raise SystemExit(1)
    return int(hits["PLAYER_ID"].iloc[0])


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit injury FOPC events for one player")
    parser.add_argument("--target-season", type=int, required=True, help="target_season in modeling CSV (e.g. 2023)")
    parser.add_argument("--player-id", type=int, default=None)
    parser.add_argument("--name", type=str, default=None)
    args = parser.parse_args()

    injury_year = args.target_season - 1
    pid = _resolve_player_id(args.name, args.player_id)

    events = _load_events(injury_year)
    sub = events[events["PLAYER_ID"] == pid].copy()
    if sub.empty:
        print(f"No qualifying injury events for PLAYER_ID={pid} in injury_fopc_events_{injury_year}.csv")
        print("(Player may have injury_* = 0 in modeling from aggregation over zero events.)")
        return

    agg_path = _PROCESSED / f"injury_fopc_features_{injury_year}.csv"
    if agg_path.exists():
        agg = pd.read_csv(agg_path)
        row = agg[agg["PLAYER_ID"] == pid]
        if not row.empty:
            print(f"\nAggregated features (what modeling sees) from {agg_path.name}:")
            cols = [
                c
                for c in [
                    "PLAYER_NAME",
                    "injury_production_delta",
                    "injury_minutes_delta",
                    "injury_extra_miss",
                    "max_risk_level",
                    "n_injury_events",
                    "injury_rule_reasons",
                ]
                if c in row.columns
            ]
            print(row[cols].to_string(index=False))

    if _MODELING.exists():
        m = pd.read_csv(_MODELING)
        mr = m[(m["PLAYER_ID"] == pid) & (m["target_season"] == args.target_season)]
        if not mr.empty:
            print(f"\nModeling row (target_season={args.target_season}):")
            show = [
                "injury_production_delta",
                "injury_minutes_delta",
                "injury_extra_miss",
                "games_played",
                "gp_prior_blended",
                "gp_lag1",
            ]
            show = [c for c in show if c in mr.columns]
            print(mr[show].to_string(index=False))

    print(f"\nEvent-level audit ({len(sub)} rows) from injury_fopc_events_{injury_year}.csv:")
    pd.set_option("display.max_colwidth", 80)
    pd.set_option("display.width", 200)
    display_cols = [
        "date",
        "notes",
        "has_surgery",
        "severe",
        "returned",
        "off_season",
        "near_training_camp",
        "risk_level",
        "days_to_preseason_ref",
        "rule_reason",
        "production_delta",
        "minutes_delta",
        "extra_miss",
        "days_missed",
        "games_missed",
    ]
    print(sub[display_cols].to_string(index=False))


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(1) from exc
