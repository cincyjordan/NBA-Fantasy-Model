"""
NBA roster sources for analysis.

Season suffix convention (matches project game/roster file years):
  \"2024\" -> NBA API season \"2023-24\" (regular season ending calendar year 2024).

Rules
-----
- **Historical / latest observed** snapshots come from processed
  ``roster_roles_players_{season}.csv`` only — not live NBA roster endpoints.
- **Target season** (predict-forward) opening baseline uses ``get_opening_day_roster()``:
  an *approximation* of the true opening roster (NBA Stats does not expose historical
  day-one roster snapshots). We union players from the first N regular-season games'
  box scores (captures DNPs / injuries / inactive lists) and merge with
  ``CommonTeamRoster`` for that season as a fallback, cached under ``data/raw/``.

Legacy ``rosters_{season}.csv`` may still be read by ``get_nba_roster_from_source()``
if present; that helper does not fetch live rosters. ``get_opening_day_roster()`` uses
CommonTeamRoster only as part of the target-season opening *approximation* described above.
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parents[2]
RAW_DATA = BASE / "data" / "raw"
PROCESSED_DEFAULT = BASE / "data" / "processed"


def expected_nba_team_count() -> int:
    """NBA league team count from static list (typically 30)."""
    from nba_api.stats.static import teams as nba_teams

    return len(nba_teams.get_teams())

MAX_RETRIES = 3
RETRY_SLEEP = 2.0
SLEEP_BETWEEN_TEAMS = 0.65
# First N regular-season games per team to union for early-season roster coverage.
DEFAULT_OPENING_WINDOW_GAMES = 3


def season_suffix_to_nba_api(season_suffix: str) -> str:
    """
    Map file-style year to NBA Stats season string.

    Examples
    --------
    \"2023\" -> \"2022-23\"
    \"2025\" -> \"2024-25\"
    """
    y = int(str(season_suffix).strip())
    return f"{y - 1}-{str(y)[2:]}"


def _roster_cache_path(season_suffix: str, raw_dir: Path) -> Path:
    return raw_dir / f"rosters_{season_suffix}.csv"


def _opening_day_cache_path(season_suffix: str, raw_dir: Path) -> Path:
    return raw_dir / f"opening_day_rosters_{season_suffix}.csv"


def _load_standard_cache(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path)
        need = {"player_id", "player_name", "team", "season"}
        if not need.issubset(df.columns):
            return None
        return df
    except Exception:
        return None


def _save_cache(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _load_processed_roster_fallback(season_suffix: str, processed_dir: Path) -> pd.DataFrame | None:
    path = processed_dir / f"roster_roles_players_{season_suffix}.csv"
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path)
        if "PLAYER_NAME" in df.columns and "player_name" not in df.columns:
            df = df.rename(columns={"PLAYER_NAME": "player_name"})
        pid = df.get("PLAYER_ID", df.get("player_id"))
        out = pd.DataFrame(
            {
                "player_id": pd.to_numeric(pid, errors="coerce"),
                "player_name": df["player_name"].astype(str),
                "team": df["team"].astype(str).str.strip().str.upper(),
                "season": int(season_suffix),
            }
        )
        out = out.dropna(subset=["team", "player_id"])
        out["player_id"] = out["player_id"].astype(int)
        if "minutes" in df.columns:
            out["_minutes"] = pd.to_numeric(df["minutes"], errors="coerce").fillna(0)
            out = out.sort_values("_minutes", ascending=False).drop_duplicates(
                subset=["player_id"], keep="first"
            )
            out = out.drop(columns=["_minutes"])
        else:
            out = out.drop_duplicates(subset=["player_id"], keep="first")
        return out
    except Exception:
        return None


def load_processed_season_roster(season: str, processed_dir: Path | None = None) -> pd.DataFrame:
    """
    Latest / historical season snapshot from roster_roles_players_{season}.csv only.

    Use this for the \"previous\" side of offseason roster comparison (not opening day).
    """
    processed_dir = processed_dir or PROCESSED_DEFAULT
    fb = _load_processed_roster_fallback(str(season).strip(), processed_dir)
    if fb is None:
        return pd.DataFrame(columns=["player_id", "player_name", "team", "season"])
    return fb


def _first_n_regular_season_game_ids(
    team_id: int, nba_season: str, n_games: int
) -> list[str]:
    """Chronologically first ``n_games`` regular-season game IDs for a team."""
    from nba_api.stats.endpoints import teamgamelog

    n_games = max(1, int(n_games))
    for attempt in range(MAX_RETRIES):
        try:
            log = teamgamelog.TeamGameLog(
                team_id=team_id,
                season=nba_season,
                season_type_all_star="Regular Season",
                timeout=60,
            )
            frame = log.get_data_frames()[0]
            if frame.empty or "GAME_DATE" not in frame.columns:
                return []
            frame = frame.copy()
            frame["_dt"] = pd.to_datetime(
                frame["GAME_DATE"], format="%b %d, %Y", errors="coerce"
            )
            frame = frame.dropna(subset=["_dt"]).sort_values("_dt")
            if frame.empty:
                return []
            out: list[str] = []
            for i in range(min(n_games, len(frame))):
                gid = frame.iloc[i]["Game_ID"]
                s = str(gid).strip()
                out.append(s.zfill(10) if s.isdigit() else s)
            return out
        except Exception:
            time.sleep(RETRY_SLEEP)
    return []


def _players_from_boxscore_v3(game_id: str, team_id: int, abbr: str) -> pd.DataFrame:
    from nba_api.stats.endpoints import boxscoretraditionalv3

    bs = boxscoretraditionalv3.BoxScoreTraditionalV3(game_id=game_id, timeout=60)
    ps = bs.get_data_frames()[0]
    if ps.empty:
        return pd.DataFrame(columns=["player_id", "player_name"])
    sub = ps[ps["teamId"] == team_id].copy()
    if sub.empty:
        sub = ps[ps["teamTricode"].astype(str).str.upper() == abbr.upper()].copy()
    if sub.empty:
        return pd.DataFrame(columns=["player_id", "player_name"])
    fn = sub.get("firstName", pd.Series([""] * len(sub)))
    ln = sub.get("familyName", pd.Series([""] * len(sub)))
    name_i = sub.get("nameI", pd.Series([""] * len(sub)))
    names = (fn.astype(str).str.strip() + " " + ln.astype(str).str.strip()).str.strip()
    names = names.where(names.str.len() > 1, name_i.astype(str).str.strip())
    out = pd.DataFrame(
        {
            "player_id": pd.to_numeric(sub["personId"], errors="coerce"),
            "player_name": names,
        }
    )
    out = out.dropna(subset=["player_id"])
    out = out[out["player_id"] > 0]
    out["player_id"] = out["player_id"].astype(int)
    return out.drop_duplicates(subset=["player_id"], keep="first")


def _players_from_boxscore_v2(game_id: str, team_id: int, abbr: str) -> pd.DataFrame:
    from nba_api.stats.endpoints import boxscoretraditionalv2

    bs = boxscoretraditionalv2.BoxScoreTraditionalV2(game_id=game_id, timeout=60)
    ps = bs.get_data_frames()[0]
    if ps.empty:
        return pd.DataFrame(columns=["player_id", "player_name"])
    sub = ps[ps["TEAM_ID"] == team_id].copy()
    if sub.empty:
        sub = ps[ps["TEAM_ABBREVIATION"].astype(str).str.upper() == abbr.upper()].copy()
    if sub.empty:
        return pd.DataFrame(columns=["player_id", "player_name"])
    out = pd.DataFrame(
        {
            "player_id": pd.to_numeric(sub["PLAYER_ID"], errors="coerce"),
            "player_name": sub["PLAYER_NAME"].astype(str).str.strip(),
        }
    )
    out = out.dropna(subset=["player_id"])
    out = out[out["player_id"] > 0]
    out["player_id"] = out["player_id"].astype(int)
    return out.drop_duplicates(subset=["player_id"], keep="first")


def _players_from_commonteamroster(team_id: int, nba_season: str) -> pd.DataFrame:
    """NBA Stats team roster endpoint (season-level); supplements early box-score union."""
    from nba_api.stats.endpoints import commonteamroster

    for attempt in range(MAX_RETRIES):
        try:
            roster = commonteamroster.CommonTeamRoster(
                team_id=team_id,
                season=nba_season,
                timeout=60,
            )
            dfs = roster.get_data_frames()
            if not dfs:
                return pd.DataFrame(columns=["player_id", "player_name"])
            raw = dfs[0]
            cmap = {str(c).upper(): c for c in raw.columns}
            pcol = cmap.get("PLAYER")
            idcol = cmap.get("PLAYER_ID")
            if not pcol or not idcol:
                return pd.DataFrame(columns=["player_id", "player_name"])
            out = pd.DataFrame(
                {
                    "player_id": pd.to_numeric(raw[idcol], errors="coerce"),
                    "player_name": raw[pcol].astype(str).str.strip(),
                }
            )
            out = out.dropna(subset=["player_id"])
            out = out[out["player_id"] > 0]
            out["player_id"] = out["player_id"].astype(int)
            return out.drop_duplicates(subset=["player_id"], keep="first")
        except Exception:
            time.sleep(RETRY_SLEEP)
    return pd.DataFrame(columns=["player_id", "player_name"])


def _opening_roster_approx_one_team(
    team_id: int,
    abbr: str,
    nba_season: str,
    opening_window_games: int,
) -> pd.DataFrame | None:
    """
    Approximate opening-day roster: union of players in first N regular-season games
    (box score rows include 0-minute / DNP) plus any extra players on CommonTeamRoster.
    """
    gids = _first_n_regular_season_game_ids(team_id, nba_season, opening_window_games)
    by_id: dict[int, str] = {}
    for gid in gids:
        pl = None
        for _ in range(MAX_RETRIES):
            try:
                try:
                    pl = _players_from_boxscore_v3(gid, team_id, abbr)
                except Exception:
                    pl = _players_from_boxscore_v2(gid, team_id, abbr)
                break
            except Exception:
                time.sleep(RETRY_SLEEP)
        if pl is not None and not pl.empty:
            for _, r in pl.iterrows():
                pid = int(r["player_id"])
                nm = str(r["player_name"])
                if pid not in by_id or len(nm) > len(by_id[pid]):
                    by_id[pid] = nm
        time.sleep(0.25)

    api_pl = _players_from_commonteamroster(team_id, nba_season)
    if not api_pl.empty:
        for _, r in api_pl.iterrows():
            pid = int(r["player_id"])
            nm = str(r["player_name"])
            if pid not in by_id:
                by_id[pid] = nm
            elif len(nm) > len(by_id[pid]):
                by_id[pid] = nm

    if not by_id:
        return None
    rows = [
        {"player_id": pid, "player_name": name, "team": abbr.upper()}
        for pid, name in sorted(by_id.items())
    ]
    return pd.DataFrame(rows)


def _fetch_approx_opening_roster_all_teams(
    nba_season: str, opening_window_games: int
) -> pd.DataFrame:
    from nba_api.stats.static import teams as nba_teams

    team_list = nba_teams.get_teams()
    # Tracked for completeness checks (IDs vs abbreviations should align 1:1 per team).
    expected_team_ids = {int(t["id"]) for t in team_list}
    expected_team_abbrs = {str(t["abbreviation"]).strip().upper() for t in team_list}
    if len(expected_team_abbrs) != len(expected_team_ids):
        raise RuntimeError(
            f"Static team list ID/abbr mismatch: {len(expected_team_ids)} ids vs "
            f"{len(expected_team_abbrs)} abbrs"
        )
    expected_n = len(expected_team_abbrs)
    frames: list[pd.DataFrame] = []
    last_err: Exception | None = None

    for t in team_list:
        tid = int(t["id"])
        abbr = str(t["abbreviation"]).strip().upper()
        chunk = None
        try:
            chunk = _opening_roster_approx_one_team(
                tid, abbr, nba_season, opening_window_games
            )
        except Exception as e:
            last_err = e
        if chunk is not None and not chunk.empty:
            frames.append(chunk)
        time.sleep(SLEEP_BETWEEN_TEAMS)

    if not frames:
        raise RuntimeError(
            f"Opening roster fetch failed for NBA season {nba_season}: {last_err!r}"
        )
    out = pd.concat(frames, ignore_index=True)
    out["team"] = out["team"].astype(str).str.upper()
    out = out.drop_duplicates(subset=["player_id", "team"], keep="first")

    found_team_abbrs = set(out["team"].unique())
    missing_teams = expected_team_abbrs - found_team_abbrs
    if missing_teams:
        print(f"[WARNING] Missing teams in opening roster: {sorted(missing_teams)}")
        recovered_frames: list[pd.DataFrame] = []
        for t in team_list:
            abbr = str(t["abbreviation"]).strip().upper()
            if abbr not in missing_teams:
                continue
            tid = int(t["id"])
            fallback_df = _players_from_commonteamroster(tid, nba_season)
            if fallback_df is not None and not fallback_df.empty:
                fb = fallback_df.copy()
                fb["team"] = abbr
                recovered_frames.append(fb)
            time.sleep(SLEEP_BETWEEN_TEAMS)
        if recovered_frames:
            recovery_df = pd.concat(recovered_frames, ignore_index=True)
            out = pd.concat([out, recovery_df], ignore_index=True)
            out["team"] = out["team"].astype(str).str.upper()
            out = out.drop_duplicates(subset=["player_id", "team"], keep="first")

    final_teams = set(out["team"].unique())
    if len(final_teams) < expected_n:
        raise RuntimeError(
            f"Opening roster incomplete: only {len(final_teams)} teams loaded "
            f"(expected {expected_n}). Missing: {sorted(expected_team_abbrs - final_teams)}"
        )
    return out


def get_opening_day_roster(
    season: str,
    *,
    raw_dir: Path | None = None,
    force_refresh: bool = False,
    opening_window_games: int = DEFAULT_OPENING_WINDOW_GAMES,
) -> pd.DataFrame:
    """
    Approximate regular-season opening roster for *target* predict-forward season only.

    This is an approximation: the NBA does not publish historical \"opening day\" roster
    snapshots. We union players appearing in each team's first ``opening_window_games``
    regular-season box scores (including 0-minute / DNP lines) and merge with
    ``CommonTeamRoster`` for the same season to add anyone missing from those games.

    Returns columns: player_id, player_name, team, season.

    Cached at data/raw/opening_day_rosters_{season}.csv. Change ``opening_window_games``
    and use ``force_refresh=True`` to rebuild. On fetch failure, returns stale cache if present.
    """
    raw_dir = raw_dir or RAW_DATA
    season_suffix = str(season).strip()
    season_int = int(season_suffix)
    nba_season = season_suffix_to_nba_api(season_suffix)
    cache_path = _opening_day_cache_path(season_suffix, raw_dir)

    empty = pd.DataFrame(columns=["player_id", "player_name", "team", "season"])
    expected_n = expected_nba_team_count()

    if not force_refresh:
        cached = _load_standard_cache(cache_path)
        if cached is not None and len(cached) > 0:
            team_count = cached["team"].astype(str).str.upper().nunique()
            if team_count < expected_n:
                print(
                    f"[WARNING] Cached opening roster has only {team_count} teams "
                    f"(expected {expected_n}) — rebuilding..."
                )
            else:
                c = cached.copy()
                c["season"] = season_int
                return c

    try:
        api_df = _fetch_approx_opening_roster_all_teams(
            nba_season, opening_window_games=opening_window_games
        )
        api_df["season"] = season_int
        api_df["team"] = api_df["team"].astype(str).str.upper()
        _save_cache(api_df, cache_path)
        print(f"[INFO] Opening roster built for {season_suffix}:")
        print(
            f"Teams: {api_df['team'].nunique()} | Players: {len(api_df)}"
        )
        return api_df
    except Exception as exc:
        print(f"[ERROR] Opening roster fetch failed for {season_suffix}: {exc}")
        stale = _load_standard_cache(cache_path)
        if stale is not None and len(stale) > 0:
            stc = stale["team"].astype(str).str.upper().nunique()
            if stc >= expected_n:
                s = stale.copy()
                s["season"] = season_int
                print(
                    f"[INFO] Using complete stale cache: {stc} teams | {len(s)} players"
                )
                return s
            print(
                f"[WARNING] Stale opening roster cache also incomplete "
                f"({stc} teams); returning empty."
            )
        return empty


def get_nba_roster_from_source(
    season: str,
    *,
    raw_dir: Path | None = None,
    processed_dir: Path | None = None,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Legacy helper: processed roster_roles first, else optional old rosters_{season}.csv cache.

    Does **not** call CommonTeamRoster. For offseason compare, use
    ``load_processed_season_roster`` + ``get_opening_day_roster`` instead.

    force_refresh is ignored (no live pull); kept for API compatibility with callers.
    """
    _ = force_refresh
    raw_dir = raw_dir or RAW_DATA
    processed_dir = processed_dir or PROCESSED_DEFAULT
    season_suffix = str(season).strip()
    season_int = int(season_suffix)

    proc = _load_processed_roster_fallback(season_suffix, processed_dir)
    if proc is not None and len(proc) > 0:
        return proc

    legacy = _load_standard_cache(_roster_cache_path(season_suffix, raw_dir))
    if legacy is not None and len(legacy) > 0:
        out = legacy.copy()
        out["season"] = season_int
        return out

    return pd.DataFrame(columns=["player_id", "player_name", "team", "season"])


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="Build data/raw/opening_day_rosters_{YEAR}.csv via NBA Stats (early-season box scores + roster fallback)."
    )
    parser.add_argument(
        "season",
        nargs="?",
        default="2024",
        help="File-style season end year, e.g. 2024 -> 2023-24 (default: 2024).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Refetch even if a complete cache file already exists.",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=DEFAULT_OPENING_WINDOW_GAMES,
        help=f"First N regular-season games per team to union (default {DEFAULT_OPENING_WINDOW_GAMES}).",
    )
    args = parser.parse_args()
    get_opening_day_roster(
        args.season,
        force_refresh=args.force,
        opening_window_games=args.window,
    )
    sys.exit(0)
