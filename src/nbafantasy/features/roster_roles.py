"""
NBA roster construction & player roles from game logs.

Descriptive system: minutes = opportunity, usage = offensive role (BR-style).
Loads processed game_level_dataset, aggregates to player-team-season, computes usage %,
league-wide role tiers, and team-level roster summaries.

Multi-team / traded-player handling (see module constants below):
  - **Stint significance** (high games + high mpg): stints that qualify are pooled into a
    season-level blended usage row (Durant-style continuity across BKN + PHX).
  - **Stints below significance**: excluded from that blend so short noisy samples (Bones on
    LAC) do not pull a star’s season prior toward a fake “role.”
  - **Option rank / team top-3**: only “starter or heavy-minute” stints participate so high
    USG% on low minutes does not crowd real alphas in the pecking order.

Outputs:
  - roster_roles_players_{year}.csv — one row per player-team **stint** (audit + per-team rank).
  - roster_roles_player_season_{year}.csv — one row per **player** (blended prior for modeling).
  - roster_roles_teams_{year}.csv — team summaries (top options use eligible stints only).

Run:
  python -m nbafantasy.features.roster_roles
  python -m nbafantasy.features.roster_roles 2023   # uses game_level_dataset_2023.csv
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from nbafantasy.paths import DATA_PROCESSED as PROCESSED, REPO_ROOT as BASE

# Minutes filter (rotation players only)
MIN_MINUTES_PER_GAME = 8
LOW_CONFIDENCE_TOTAL_MINUTES = 300

# ---------------------------------------------------------------------------
# Traded-player / stint policy (documented for downstream FOPC + modeling)
#
# A **stint** = one row (PLAYER_ID, team) for that season — e.g. two rows if the player was
# traded. Raw BR-style usage% is computed per stint (correct team possession denominator).
#
# **Stint significance (pooling into season blend)**  
# If BOTH conditions hold, the stint is **eligible to be pooled** with other significant stints
# when building the player-season blended usage (weighted by minutes on those stints):
#   - games_played strictly greater than 30  -> we use >= 31 below
#   - minutes_per_game >= STINT_MIN_MPG_FOR_AGGREGATION
# Stints that fail remain **out** of the blend (dropped for aggregation). If no stint
# qualifies, we fall back to **all** stints for that player so we do not lose the player row
# entirely (flagged as low-quality aggregation).
#
# **Option rank / team top-3 / “crowding” pecking order**  
# Crowding is modeled as a **starter or heavy-minute** phenomenon: a bench gunner with high
# USG% in 18 mpg should not rank above real closers. Only stints that pass BOTH:
#   - games_played >= OPTION_RANK_MIN_GAMES
#   - minutes_per_game >= OPTION_RANK_MIN_MPG
# participate in within-team usage ordering and in team-level top1/top2/top3 names.
# ---------------------------------------------------------------------------
STINT_MIN_GAMES_FOR_AGGREGATION = 31
STINT_MIN_MPG_FOR_AGGREGATION = 30.0

OPTION_RANK_MIN_GAMES = 25
OPTION_RANK_MIN_MPG = 25.0

# Fixed team regulation minutes per game (5 * 48)
TEAM_MINUTES_PER_GAME = 240

# Usage tier cutoffs (league-wide, descriptive)
def usage_tier_label(usage: float) -> str:
    if pd.isna(usage) or usage < 0:
        return "Unknown"
    if usage >= 30:
        return "Elite Primary"
    if usage >= 25:
        return "Primary Creator"
    if usage >= 20:
        return "Secondary"
    if usage >= 15:
        return "Connector / Role"
    return "Low Usage"


def minutes_tier_label(mpg: float) -> str:
    if pd.isna(mpg):
        return "Unknown"
    if mpg >= 34:
        return "Heavy"
    if mpg >= 28:
        return "Starter"
    if mpg >= 20:
        return "Rotation"
    return "Bench"


# Combined role labels (usage tier x minutes tier)
ROLE_MATRIX = {
    ("Elite Primary", "Heavy"): "Franchise Player",
    ("Elite Primary", "Starter"): "Franchise Player",
    ("Elite Primary", "Rotation"): "Primary Load Manager",
    ("Elite Primary", "Bench"): "Situational Star",
    ("Primary Creator", "Heavy"): "Primary Engine",
    ("Primary Creator", "Starter"): "Core Option",
    ("Primary Creator", "Rotation"): "Sixth Man Scorer",
    ("Primary Creator", "Bench"): "Bench Spark",
    ("Secondary", "Heavy"): "Two-Way Starter",
    ("Secondary", "Starter"): "Supporting Scorer",
    ("Secondary", "Rotation"): "Rotation Scorer",
    ("Secondary", "Bench"): "Depth Scorer",
    ("Connector / Role", "Heavy"): "High-Minute Connector",
    ("Connector / Role", "Starter"): "Starter Specialist",
    ("Connector / Role", "Rotation"): "Role Player",
    ("Connector / Role", "Bench"): "Specialist",
    ("Low Usage", "Heavy"): "Defensive Anchor / Finisher",
    ("Low Usage", "Starter"): "Low-Usage Starter",
    ("Low Usage", "Rotation"): "Bench Energy",
    ("Low Usage", "Bench"): "Limited Role",
}


def role_label(ut: str, mt: str) -> str:
    return ROLE_MATRIX.get((ut, mt), f"{ut} + {mt}")


def parse_team_from_matchup(matchup: str) -> str:
    """First token in MATCHUP is team (e.g. 'LAL @ GSW' -> LAL)."""
    if not matchup or not isinstance(matchup, str):
        return ""
    m = re.match(r"^([A-Za-z0-9.]+)", matchup.strip())
    return m.group(1).upper() if m else ""


def load_game_level(year: str) -> pd.DataFrame:
    path = PROCESSED / f"game_level_dataset_{year}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path} — run feature pipeline first.")
    df = pd.read_csv(path)
    need = {"PLAYER_NAME", "MATCHUP", "MIN", "FGA", "FTA", "TOV"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"game_level missing columns: {missing}")
    return df


def aggregate_player_team(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["team"] = df["MATCHUP"].map(parse_team_from_matchup)
    df = df[df["team"].str.len() > 0]
    for c in ("MIN", "FGA", "FTA", "TOV"):
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)

    g = (
        df.groupby(["PLAYER_ID", "PLAYER_NAME", "team"], dropna=False)
        .agg(
            games_played=("Game_ID", "nunique"),
            minutes=("MIN", "sum"),
            fga=("FGA", "sum"),
            fta=("FTA", "sum"),
            tov=("TOV", "sum"),
        )
        .reset_index()
    )
    g["minutes_per_game"] = g["minutes"] / g["games_played"].replace(0, pd.NA)
    return g


def team_games_played(df: pd.DataFrame) -> pd.Series:
    """Approx team games played from distinct game IDs per team."""
    d = df.copy()
    d["team"] = d["MATCHUP"].map(parse_team_from_matchup)
    return d.groupby("team")["Game_ID"].nunique()


def add_team_totals(players: pd.DataFrame, team_games: pd.Series) -> pd.DataFrame:
    """Merge team season FGA/FTA/TOV and team game count."""
    team_tot = (
        players.groupby("team")
        .agg(
            team_fga=("fga", "sum"),
            team_fta=("fta", "sum"),
            team_tov=("tov", "sum"),
        )
        .reset_index()
    )
    team_tot["team_games"] = team_tot["team"].map(team_games).fillna(0).astype(int)
    out = players.merge(team_tot, on="team", how="left")
    return out


def compute_usage(row: pd.Series) -> float:
    """
    Basketball Reference-style usage % (season totals):

    100 * (PlayerPoss * (Tm_MP/5)) / (Player_MP * Tm_Poss)

    With Tm_MP = 240 * team_games (regulation team minutes per season proxy).
    PlayerPoss proxy = FGA + 0.44*FTA + TOV
    Tm_Poss proxy = team_fga + 0.44*team_fta + team_tov
    """
    mp = row["minutes"]
    p = row["fga"] + 0.44 * row["fta"] + row["tov"]
    t_denom = row["team_fga"] + 0.44 * row["team_fta"] + row["team_tov"]
    tg = int(row["team_games"]) if row["team_games"] > 0 else 0
    if tg <= 0 or mp <= 0 or t_denom <= 0:
        return float("nan")
    tm_mp = TEAM_MINUTES_PER_GAME * tg
    return 100.0 * p * (tm_mp / 5.0) / (mp * t_denom)


def normalize_minutes_per_team(players: pd.DataFrame) -> pd.DataFrame:
    """
    Scale minutes_per_game on each team so they sum to 240 (one game's allocation).
    Uses transform so grouping columns are preserved (avoid groupby.apply dropping 'team').
    """
    out = players.copy()
    sums = out.groupby("team")["minutes_per_game"].transform("sum")
    denom = sums.replace(0, pd.NA)
    out["minutes_per_game_normalized"] = out["minutes_per_game"] * (
        TEAM_MINUTES_PER_GAME / denom
    )
    out["minutes_per_game_normalized"] = out["minutes_per_game_normalized"].fillna(
        out["minutes_per_game"]
    )
    return out


def _stint_significant_for_aggregation(players: pd.DataFrame) -> pd.Series:
    """True when this stint’s sample is large enough to pool into a season blend."""
    gp = pd.to_numeric(players["games_played"], errors="coerce")
    mpg = pd.to_numeric(players["minutes_per_game"], errors="coerce")
    return (gp >= STINT_MIN_GAMES_FOR_AGGREGATION) & (mpg >= STINT_MIN_MPG_FOR_AGGREGATION)


def _eligible_for_team_option_rank(players: pd.DataFrame) -> pd.Series:
    """True when this stint should participate in within-team usage pecking order / top-3."""
    gp = pd.to_numeric(players["games_played"], errors="coerce")
    mpg = pd.to_numeric(players["minutes_per_game"], errors="coerce")
    return (gp >= OPTION_RANK_MIN_GAMES) & (mpg >= OPTION_RANK_MIN_MPG)


def assign_option_rank_on_team(players: pd.DataFrame) -> pd.DataFrame:
    """
    Per stint: rank 1 = highest usage_pct among **eligible** teammates on the same team.
    Ineligible stints get NaN (downstream treats as “not in the pecking order” for option rank).
    """
    out = players.copy()
    out["option_rank_on_team"] = np.nan
    for team, g in out.groupby("team", sort=True):
        elig_idx = g.index[g["eligible_for_team_option_rank"]]
        if len(elig_idx) == 0:
            continue
        elig = g.loc[elig_idx].sort_values("usage_pct", ascending=False)
        for rnk, idx in enumerate(elig.index, start=1):
            out.loc[idx, "option_rank_on_team"] = float(rnk)
    return out


def build_player_season_rollup(players: pd.DataFrame) -> pd.DataFrame:
    """
    One row per player: blended usage across stints, primary team, rank on primary team.

    **Primary team** = team where the player logged the most total minutes (tie-break: sort
    order of team name). This is the usual “where did they play the most” anchor for
    offseason same-team vs change-team logic.

    **Blended usage** = minutes-weighted mean of ``usage_pct`` over stints in the aggregation
    pool (significant stints only when at least one exists; otherwise all stints with fallback flag).
    """
    rows: list[dict] = []
    for (pid, pname), g in players.groupby(["PLAYER_ID", "PLAYER_NAME"], sort=False):
        g = g.sort_values("minutes", ascending=False)
        primary_team = str(g.iloc[0]["team"])

        sig_mask = g["stint_significant_for_aggregation"].astype(bool)
        if sig_mask.any():
            pool = g[sig_mask]
            aggregation_significant_only = True
        else:
            pool = g
            aggregation_significant_only = False

        minutes_total = float(pool["minutes"].sum())
        gp_total = float(pool["games_played"].sum())
        mpg_season = minutes_total / gp_total if gp_total > 0 else float("nan")

        w = pd.to_numeric(pool["minutes"], errors="coerce").fillna(0.0)
        u = pd.to_numeric(pool["usage_pct"], errors="coerce")
        usage_blended = float((u * w).sum() / w.sum()) if w.sum() > 0 else float("nan")

        primary_row = g[g["team"].astype(str) == primary_team]
        if primary_row.empty:
            primary_row = g.iloc[[0]]
        pr = primary_row.iloc[0]
        primary_stint_usage = float(pr["usage_pct"])
        rank_on_primary = pr.get("option_rank_on_team", np.nan)
        elig_on_primary = bool(pr.get("eligible_for_team_option_rank", False))

        low_conf = bool(minutes_total < LOW_CONFIDENCE_TOTAL_MINUTES) or (
            not aggregation_significant_only and len(pool) > 0
        )

        rows.append(
            {
                "PLAYER_ID": pid,
                "player_name": pname,
                "primary_team": primary_team,
                "games_played_season": int(round(gp_total)),
                "minutes_season": minutes_total,
                "minutes_per_game_season": mpg_season,
                "usage_season_blended": usage_blended,
                "usage_primary_stint": primary_stint_usage,
                "prior_option_rank_on_primary_team": rank_on_primary,
                "eligible_option_rank_on_primary_team": elig_on_primary,
                "n_stints": int(len(g)),
                "n_stints_in_aggregation_pool": int(len(pool)),
                "aggregation_used_significant_stints_only": bool(aggregation_significant_only),
                "low_confidence_season": bool(low_conf),
            }
        )

    season_df = pd.DataFrame(rows)
    season_df = season_df.sort_values(["primary_team", "PLAYER_ID"])
    return season_df


def run(year: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    raw = load_game_level(year)
    tg = team_games_played(raw)
    players = aggregate_player_team(raw)
    players = add_team_totals(players, tg)

    # Filter: rotation players
    players = players[players["minutes_per_game"] >= MIN_MINUTES_PER_GAME].copy()
    players["low_confidence"] = players["minutes"] < LOW_CONFIDENCE_TOTAL_MINUTES

    players["usage_pct"] = players.apply(compute_usage, axis=1)
    players = players[~players["usage_pct"].isna()].copy()

    # Stint-level eligibility flags (see module docstring).
    players["stint_significant_for_aggregation"] = _stint_significant_for_aggregation(players)
    players["eligible_for_team_option_rank"] = _eligible_for_team_option_rank(players)
    players = assign_option_rank_on_team(players)

    # League-wide tiers (same thresholds for everyone)
    players["usage_tier"] = players["usage_pct"].map(usage_tier_label)
    players["minutes_tier"] = players["minutes_per_game"].map(minutes_tier_label)
    players["role_label"] = [
        role_label(u, m) for u, m in zip(players["usage_tier"], players["minutes_tier"])
    ]

    players = normalize_minutes_per_team(players)

    season_out = build_player_season_rollup(players)

    # Player-level output columns (stint grain — one row per player-team)
    player_out = players[
        [
            "PLAYER_ID",
            "PLAYER_NAME",
            "team",
            "games_played",
            "minutes",
            "minutes_per_game",
            "minutes_per_game_normalized",
            "fga",
            "fta",
            "tov",
            "usage_pct",
            "stint_significant_for_aggregation",
            "eligible_for_team_option_rank",
            "option_rank_on_team",
            "usage_tier",
            "minutes_tier",
            "role_label",
            "low_confidence",
        ]
    ].rename(columns={"PLAYER_NAME": "player_name", "usage_pct": "usage"})
    player_out = player_out.sort_values(["team", "usage"], ascending=[True, False])

    # Team-level summary: top options and concentration use **eligible** stints only so
    # bench / tiny-sample high-USG% rows do not appear as “top1_option” ahead of real stars.
    team_rows = []
    for team, g in players.groupby("team"):
        elig = g[g["eligible_for_team_option_rank"]].sort_values("usage_pct", ascending=False)
        top3 = elig.head(3)
        names = list(top3["PLAYER_NAME"].values)
        u_top3 = top3["usage_pct"].sum()
        u_all_elig = elig["usage_pct"].sum()
        u_all_roster = g["usage_pct"].sum()
        concentration = u_top3 / u_all_elig if u_all_elig > 0 else float("nan")

        role_dist = g["role_label"].value_counts().to_dict()
        mins_by_role = (
            g.groupby("role_label")["minutes_per_game_normalized"].sum().to_dict()
        )

        team_rows.append(
            {
                "team": team,
                "team_games": int(g["team_games"].iloc[0]),
                "top1_option": names[0] if len(names) > 0 else None,
                "top2_option": names[1] if len(names) > 1 else None,
                "top3_option": names[2] if len(names) > 2 else None,
                "top3_usage_sum": u_top3,
                # Legacy name: sum of usage_pct across all rotation rows on this team (same as pre-filter).
                "roster_usage_sum": u_all_roster,
                "roster_usage_sum_eligible_only": u_all_elig,
                "usage_concentration_top3": concentration,
                "role_distribution": str(role_dist),
                "minutes_by_role_normalized": str(mins_by_role),
                "n_players": len(g),
                "n_players_option_eligible": int(elig.shape[0]),
            }
        )

    team_out = pd.DataFrame(team_rows).sort_values("team")
    return player_out, team_out, season_out


def main():
    ap = argparse.ArgumentParser(description="Roster roles from game_level_dataset")
    ap.add_argument(
        "year",
        nargs="?",
        default="2023",
        help="File suffix e.g. 2023 -> game_level_dataset_2023.csv",
    )
    args = ap.parse_args()
    year = args.year

    player_df, team_df, season_df = run(year)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    p_path = PROCESSED / f"roster_roles_players_{year}.csv"
    t_path = PROCESSED / f"roster_roles_teams_{year}.csv"
    s_path = PROCESSED / f"roster_roles_player_season_{year}.csv"
    player_df.to_csv(p_path, index=False)
    team_df.to_csv(t_path, index=False)
    season_df.to_csv(s_path, index=False)
    print(f"Wrote {len(player_df)} player-team stint rows -> {p_path}")
    print(f"Wrote {len(season_df)} player-season rows -> {s_path}")
    print(f"Wrote {len(team_df)} team rows -> {t_path}")


if __name__ == "__main__":
    main()
