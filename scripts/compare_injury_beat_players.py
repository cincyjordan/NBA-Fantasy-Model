"""Compare players in injury CSV vs beat writer articles for 2023-24 preseason."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "features"))
from injury_fopc_rules import (  # noqa: E402
    _normalize_player_name,
    filter_for_preseason_prediction,
    load_injury_facts,
)

INJ_PATH = ROOT / "data/external/nba_injuries_2018_2023.csv"
BEAT_PATH = ROOT / "data/raw/beat_writer_articles.csv"
PROC = ROOT / "data/processed"

BEAT_SEASON = 2023
BEAT_START = pd.Timestamp("2023-08-01")
BEAT_END = pd.Timestamp("2023-10-20")
TARGET_END_YEAR = 2024  # 2023-24 NBA season in repo naming


def norm_match(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", s.lower())


def load_roster_names() -> dict[str, int]:
    name_to_id: dict[str, int] = {}
    for y in ("2022", "2023", "2024"):
        p = PROC / f"game_level_dataset_{y}.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p, usecols=["PLAYER_ID", "PLAYER_NAME"])
        for _, r in df.drop_duplicates("PLAYER_ID").iterrows():
            name_to_id[str(r["PLAYER_NAME"]).strip()] = int(r["PLAYER_ID"])
    return name_to_id


def find_players_in_text(text: str, names_sorted: list[str]) -> set[str]:
    if not isinstance(text, str) or not text.strip():
        return set()
    t = " " + norm_match(text) + " "
    found: set[str] = set()
    for name in names_sorted:
        n = norm_match(name)
        if len(n) < 4:
            continue
        if f" {n} " in t or t.startswith(f"{n} "):
            found.add(name)
    return found


def map_to_roster(inj_name: str, name_to_id: dict[str, int], names_sorted: list[str]) -> str:
    if inj_name in name_to_id:
        return inj_name
    inj_l = norm_match(inj_name)
    for roster in names_sorted:
        if norm_match(roster) == inj_l:
            return roster
    return inj_name


def main() -> None:
    facts = load_injury_facts(INJ_PATH)
    inj_fopc = filter_for_preseason_prediction(facts, TARGET_END_YEAR)
    inj_players = {p for p in inj_fopc["player"].map(_normalize_player_name) if p}

    dt = pd.to_datetime(facts["date"])
    inj_calendar = {
        p
        for p in facts.loc[(dt >= "2022-10-01") & (dt <= "2023-10-22"), "player"].map(
            _normalize_player_name
        )
        if p
    }

    beat = pd.read_csv(BEAT_PATH)
    beat["date_parsed"] = pd.to_datetime(beat["date"], errors="coerce")
    beat_win = beat[
        (beat["season"] == BEAT_SEASON)
        | beat["date_parsed"].between(BEAT_START, BEAT_END, inclusive="both")
    ].copy()

    name_to_id = load_roster_names()
    names_sorted = sorted(name_to_id.keys(), key=len, reverse=True)

    beat_players: set[str] = set()
    for _, row in beat_win.iterrows():
        blob = f"{row.get('headline', '')} {row.get('full_text', '')}"
        beat_players |= find_players_in_text(blob, names_sorted)

    inj_roster = {map_to_roster(p, name_to_id, names_sorted) for p in inj_players}

    inj_keys = {norm_match(p): p for p in inj_roster}
    beat_keys = {norm_match(p): p for p in beat_players}

    overlap = sorted(
        [inj_keys.get(k) or beat_keys[k] for k in inj_keys if k in beat_keys],
        key=str.lower,
    )
    inj_only = sorted([inj_keys[k] for k in inj_keys if k not in beat_keys], key=str.lower)
    beat_only = sorted([beat_keys[k] for k in beat_keys if k not in inj_keys], key=str.lower)

    print(f"Beat articles (2023-24 preseason window): {len(beat_win)} rows")
    print(f"Beat teams: {', '.join(sorted(beat_win['team'].unique()))}")
    print()
    print("Injury (FOPC filter, target_season_end_year=2024):", len(inj_players), "players")
    print("Injury (calendar Oct 2022 – Oct 22 2023 IL):", len(inj_calendar), "players")
    print("Beat (roster name match in text):", len(beat_players), "players")
    print()
    print("OVERLAP:", len(overlap))
    print("INJURY ONLY:", len(inj_only))
    print("BEAT ONLY:", len(beat_only))

    out = PROC / "injury_beat_player_overlap_2023_24_preseason.csv"
    rows = (
        [{"player": p, "group": "both"} for p in overlap]
        + [{"player": p, "group": "injury_only"} for p in inj_only]
        + [{"player": p, "group": "beat_only"} for p in beat_only]
    )
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
