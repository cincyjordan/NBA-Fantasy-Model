"""
Movement / role FOPC features from roster continuity and target opening rosters.

This module builds player-level movement priors for a target season using:
  - data/processed/roster_roles_player_season_{prev}.csv (one row per player — preferred)
  - data/processed/roster_roles_players_{prev}.csv (stint-level: **required** for sensible
    ``target_option_rank`` — see ``TARGET_STINT_MIN_GAMES_FOR_TARGET_RANK`` below)
  - data/processed/roster_roles_teams_{prev}.csv
  - data/raw/opening_day_rosters_{target}.csv (or ``roster_roles_players_{target}.csv`` proxy if fetch fails)

**Why two player files?**  ``roster_roles.py`` writes **stints** (one row per player-team) and a
**season rollup** (blended usage across “significant” stints).  Blended usage is good for a
single “how heavy was his offensive load last year?” prior, but **sorting everyone on the
opening-day Clippers by blended USG** mis-orders players who were **mostly on another team**
(e.g. Westbrook: Laker-heavy blend ~38% can land **above** Kawhi's LAC-only ~37%).  For
``target_option_rank`` we therefore prefer each player's **prior-season stint on that opening
team** when the sample is large enough; otherwise we fall back to blended usage.

Intended use:
  - Create transparent movement-rule FOPC features.
  - Encode team-change + role-shift logic.

Role FOPC adjusts production and minutes only (multiplicative-style deltas on priors).
Games played are NOT adjusted here: keep GP signal for injury / availability FOPC and the
main model; we still use prior GP only as a sanity check for uncertainty.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parents[2]
PROCESSED_DEFAULT = BASE / "data" / "processed"
RAW_DEFAULT = BASE / "data" / "raw"


# Usage is stored as percentage points in current datasets (e.g. 36.2, 27.1).
ALPHA_USAGE = 29.0
CREATOR_USAGE = 24.0
USAGE_CROWDING_TOP3 = 78.0
# Team "usage crowding": sum of projected top-3 prior usages (percentage points) must exceed
# this before crowding overlays apply. Typical NBA teams land ~75–80+ for stars-heavy cores.

TEAM_CONTEXT_STABLE_TOP3_DELTA = 8.0
# Year-over-year stability for the **target franchise only**: compare ``roster_roles_teams``
# top3_usage_sum for that team in the prior season to the projected opening top-3 usage on
# the same team (eligible players first). This avoids flagging stars as ``fallback_neutral``
# when they change teams (wrong to compare the old franchise aggregate to the new one).

HIGH_UNCERT_MIN_PRIOR_GP = 20
# Sanity check only (does NOT change GP via role FOPC): if prior-season games_played is
# below this, prior usage / option-rank is a small sample -> mark high_uncertainty.

TARGET_STINT_MIN_GAMES_FOR_TARGET_RANK = 15
# Minimum games on the **opening-day team** in the prior season to use that team’s **stint**
# usage% for ``target_option_rank`` (and for team-level projected usage from opening players).
# Below this we fall back to season-blended ``prior_usage`` (avoids ranking on a 5-game trade
# sample).  Mid-season trade rentals with ~15–25 games still reflect their real role on that
# team better than a full-season blend from another franchise.

TARGET_STINT_MIN_MPG_FOR_TARGET_RANK = 8.0
# Matches the rotation floor in ``roster_roles`` so deep-bench garbage-time samples do not
# earn a full “option rank” slot on the new team when using a stint on that team.

# Portable-top-offense heuristic: franchise aggregate top‑3 swings when a Durant-level star joins,
# but eligible option rank can stay unchanged. If role is stable inside the top‑N hierarchy on both
# teams, treat offensive context like ``team_context_stable`` without ID lists (review N yearly).
PORTABLE_TOP_OFFENSE_MAX_RANK = 3

# Same blended USG on an incumbent ⇒ opening-only eligibility tweaks can contradict full-roster ranks.
USAGE_RANK_CROSSCHECK_ABS = 2.25
# Returning creator (not superstar) jumps teams with unchanged option-slot # — treat as cautious demotion.
SECOND_SIDE_ROLE_DOWN_RANK_MAX = 4


def _projected_top3_usage_for_team(sub: pd.DataFrame) -> float:
    """
    Sum top-3 usages on an opening-day team. Prefer option-eligible rows (matches ``roster_roles``
    top-3 methodology); if none, fall back to all known usages on the roster.
    """
    sub = sub.copy()
    u = pd.to_numeric(sub["prior_usage_for_target_rank"], errors="coerce")
    elig = sub["eligible_for_target_option_rank"].eq(True)
    elig_u = u.where(elig).dropna()
    if len(elig_u) > 0:
        top3 = sorted(elig_u.tolist(), reverse=True)[:3]
        return float(sum(top3))
    all_u = u.dropna()
    if len(all_u) == 0:
        return 0.0
    top3 = sorted(all_u.tolist(), reverse=True)[:3]
    return float(sum(top3))


@dataclass(frozen=True)
class RuleOutput:
    """Return value of _build_base_rule only (BASE layer - no crowding / promotion overlays).

    prod / mins: fractional adjustments (e.g. -0.05 = -5%) on production and minutes priors.
    gp is always 0.0 (role FOPC does not alter games played). Overlays in
    build_player_role_fopc_features may further adjust prod/mins after this.
    """

    prod: float
    mins: float
    gp: float # always 0.0; kept for a stable schema / future hooks
    uncert: float
    label: str

# Normalize team names to uppercase.
def _norm_team(x: object) -> str:
    if pd.isna(x):
        return ""
    return str(x).strip().upper()

def _to_int_series(s: pd.Series) -> pd.Series:
    """Coerce IDs to int: invalid/missing -> -1, then filter with > 0 where needed.

    CSVs often store PLAYER_ID as float/string; this gives stable keys for merges, sets,
    and rank maps without silent string/int mismatches.
    """
    return pd.to_numeric(s, errors="coerce").fillna(-1).astype(int)

# load previous players data
def _load_prev_players(prev_season: int, processed_dir: Path) -> pd.DataFrame:
    """
    One row per player for the **prior** season.

    Preferred source is ``roster_roles_player_season_{prev}.csv`` (blended usage across
    significant stints, primary team, eligibility flags). If missing, falls back to
    ``roster_roles_players_{prev}.csv`` and collapses to primary team = team with max minutes.
    """
    season_path = processed_dir / f"roster_roles_player_season_{prev_season}.csv"
    stint_path = processed_dir / f"roster_roles_players_{prev_season}.csv"

    if season_path.exists():
        df = pd.read_csv(season_path).copy()
        need = {
            "PLAYER_ID",
            "primary_team",
            "usage_season_blended",
            "minutes_per_game_season",
            "games_played_season",
            "eligible_option_rank_on_primary_team",
        }
        missing = need - set(df.columns)
        if missing:
            raise ValueError(f"{season_path.name} missing columns: {sorted(missing)}")
        df["player_id"] = _to_int_series(df["PLAYER_ID"])
        df = df[df["player_id"] > 0].copy()
        df["prev_team"] = df["primary_team"].map(_norm_team)
        df["prior_usage"] = pd.to_numeric(df["usage_season_blended"], errors="coerce")
        df["prior_mpg"] = pd.to_numeric(df["minutes_per_game_season"], errors="coerce")
        df["prior_gp"] = pd.to_numeric(df["games_played_season"], errors="coerce")
        df["eligible_option_rank_on_primary_team"] = (
            df["eligible_option_rank_on_primary_team"].fillna(False).astype(bool)
        )
        return df[
            [
                "player_id",
                "prev_team",
                "prior_usage",
                "prior_mpg",
                "prior_gp",
                "eligible_option_rank_on_primary_team",
            ]
        ].dropna(subset=["prev_team"])

    if not stint_path.exists():
        raise FileNotFoundError(
            f"Missing roster roles for prior season: need {season_path.name} or {stint_path.name}"
        )

    raw = pd.read_csv(stint_path).copy()
    need = {"PLAYER_ID", "team", "usage", "minutes_per_game", "games_played"}
    missing = need - set(raw.columns)
    if missing:
        raise ValueError(f"{stint_path.name} missing columns: {sorted(missing)}")
    raw["PLAYER_ID"] = _to_int_series(raw["PLAYER_ID"])
    raw = raw[raw["PLAYER_ID"] > 0].copy()
    raw["team"] = raw["team"].map(_norm_team)
    raw["usage"] = pd.to_numeric(raw["usage"], errors="coerce")
    raw["minutes_per_game"] = pd.to_numeric(raw["minutes_per_game"], errors="coerce")
    raw["games_played"] = pd.to_numeric(raw["games_played"], errors="coerce")
    raw["minutes"] = pd.to_numeric(raw.get("minutes", np.nan), errors="coerce")
    if raw["minutes"].isna().all():
        raw["minutes"] = raw["minutes_per_game"] * raw["games_played"]

    elig_col = "eligible_for_team_option_rank"
    if elig_col not in raw.columns:
        raw[elig_col] = True

    rows = []
    for pid, g in raw.groupby("PLAYER_ID", sort=False):
        g = g.sort_values("minutes", ascending=False)
        top = g.iloc[0]
        rows.append(
            {
                "player_id": int(pid),
                "prev_team": _norm_team(top["team"]),
                "prior_usage": float(top["usage"]),
                "prior_mpg": float(top["minutes_per_game"]),
                "prior_gp": float(top["games_played"]),
                "eligible_option_rank_on_primary_team": bool(top.get(elig_col, True)),
            }
        )
    return pd.DataFrame(rows)

# Deals with the fact that some players have multiple stints on the same team in the prior season
def _load_prev_stints_long(prev_season: int, processed_dir: Path) -> pd.DataFrame:
    """
    Prior-season **stint** grain: one row per (player_id, team).

    Used only for ``target_option_rank`` and team-level usage projections that must compare
    apples-to-apples on the opening-day team not season-blended USG from another team.
    """
    path = processed_dir / f"roster_roles_players_{prev_season}.csv"
    if not path.exists():
        return pd.DataFrame(
            columns=[
                "player_id",
                "team",
                "usage",
                "games_played",
                "minutes_per_game",
            ]
        )
    df = pd.read_csv(path).copy()
    need = {"PLAYER_ID", "team", "usage", "games_played", "minutes_per_game"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"{path.name} missing columns for stint load: {sorted(missing)}")
    df["player_id"] = _to_int_series(df["PLAYER_ID"])
    df = df[df["player_id"] > 0].copy()
    df["team"] = df["team"].map(_norm_team)
    df["usage"] = pd.to_numeric(df["usage"], errors="coerce")
    df["games_played"] = pd.to_numeric(df["games_played"], errors="coerce")
    df["minutes_per_game"] = pd.to_numeric(df["minutes_per_game"], errors="coerce")
    out = df[
        ["player_id", "team", "usage", "games_played", "minutes_per_game"]
    ].dropna(subset=["team"])
    return out.drop_duplicates(["player_id", "team"], keep="first")

# More accurate usage score for target team context
# This function builds the usage score and eligibility used only for ``target_option_rank`` and for
# team-level projected usage sums that should reflect “role on this team,” not a
# Laker-heavy blend for someone who finished the year as a Clipper for example.
#
# Returns two Series aligned to ``base``’s row order.
#
# If stints.empty, it falls back to the season-blended USG from the primary team.
# Otherwise, it uses the stint-on-team USG when available; else same as season blended.
def _prior_usage_for_target_team_context(
    base: pd.DataFrame,
    stints: pd.DataFrame,
) -> tuple[pd.Series, pd.Series]:
    """
    Build the usage score + eligibility used **only** for ``target_option_rank`` and for
    team-level projected usage sums that should reflect “role on this team,” not a
    Laker-heavy blend for someone who finished the year as a Clipper.

    Returns two Series aligned to ``base``’s row order.
    """
    if stints.empty:
        u = pd.to_numeric(base["prior_usage"], errors="coerce")
        elig = base["eligible_option_rank_on_primary_team"].eq(True)
        return u, elig

    st = stints.rename(
        columns={
            "usage": "stint_usage",
            "games_played": "stint_gp",
            "minutes_per_game": "stint_mpg",
        }
    )
    m = base.merge(st, on=["player_id", "team"], how="left")
    blended = pd.to_numeric(m["prior_usage"], errors="coerce")
    use_stint = (
        m["stint_usage"].notna()
        & (m["stint_gp"] >= TARGET_STINT_MIN_GAMES_FOR_TARGET_RANK)
        & (m["stint_mpg"] >= TARGET_STINT_MIN_MPG_FOR_TARGET_RANK)
    )
    prior_for_rank = np.where(use_stint, m["stint_usage"], blended)

    prev_nt = m["prev_team"].map(_norm_team)
    tgt_nt = m["team"].map(_norm_team)
    same_team = prev_nt.notna() & (prev_nt == tgt_nt)
    base_elig = m["eligible_option_rank_on_primary_team"].eq(True)

    stint_elig = (
        m["stint_usage"].notna()
        & (m["stint_gp"] >= TARGET_STINT_MIN_GAMES_FOR_TARGET_RANK)
        & (m["stint_mpg"] >= TARGET_STINT_MIN_MPG_FOR_TARGET_RANK)
    )
    # Stint qualifies; OR off-season / new team (compare blended vs teammates); OR same team
    # with primary-stint eligibility from roster_roles.
    eligible = stint_elig | (~same_team) | (same_team & base_elig)
    return (
        pd.Series(prior_for_rank, index=m.index, dtype=float),
        eligible,
    )


# load previous teams data
def _load_prev_teams(prev_season: int, processed_dir: Path) -> pd.DataFrame:
    path = processed_dir / f"roster_roles_teams_{prev_season}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing previous team roles file: {path}")
    df = pd.read_csv(path).copy()
    need = {"team", "top3_usage_sum"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"{path.name} missing columns: {sorted(missing)}")
    df["team"] = df["team"].map(_norm_team)
    df["top3_usage_sum"] = pd.to_numeric(df["top3_usage_sum"], errors="coerce")
    return df[["team", "top3_usage_sum"]].dropna(subset=["team"])

# load target opening roster data
def _load_target_opening(target_season: int, raw_dir: Path, processed_dir: Path) -> pd.DataFrame:
    """
    Prefer ``opening_day_rosters_{season}.csv`` if present.

    Otherwise use ``roster_roles_players_{season}.csv`` (same season as the target label —
    must run ``roster_roles.py`` first). Only if those are missing do we call the NBA Stats
    builder (slow / may fail for old seasons).
    """
    import sys

    src_dir = Path(__file__).resolve().parent.parent
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    from analysis.nba_roster_source import get_opening_day_roster, load_processed_season_roster

    path = raw_dir / f"opening_day_rosters_{target_season}.csv"
    if path.exists():
        df = pd.read_csv(path).copy()
    else:
        fb = load_processed_season_roster(str(target_season), processed_dir)
        if len(fb) > 0:
            print(
                f"[INFO] Using roster_roles_players_{target_season}.csv as target roster "
                f"(no {path.name})."
            )
            df = fb.copy()
        else:
            print(
                f"[INFO] Missing {path.name} and roster_roles for {target_season}; "
                f"building via NBA Stats (cached under data/raw/). This can take several minutes."
            )
            df = get_opening_day_roster(str(target_season), raw_dir=raw_dir, force_refresh=False)
            if df is None or len(df) == 0:
                raise FileNotFoundError(
                    f"Missing target opening roster: {path}\n"
                    f"Try: python src/analysis/roster_roles.py {target_season} "
                    f"or python src/analysis/nba_roster_source.py {target_season}"
                )
            df = df.copy()

    need = {"player_id", "team"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"{path.name} missing columns: {sorted(missing)}")
    if "player_name" not in df.columns:
        df["player_name"] = ""
    df["player_id"] = _to_int_series(df["player_id"])
    df["team"] = df["team"].map(_norm_team)
    df = df[df["player_id"] > 0]
    return df[["player_id", "player_name", "team"]].drop_duplicates(["player_id"], keep="first")

def _rank_within_team(df: pd.DataFrame, id_col: str, team_col: str, score_col: str) -> dict[int, int]:
    """Option rank 1 = highest score on that team (e.g. prior usage).

    Used twice: (1) rank on *previous* team, (2) projected rank on *target* team using
    prior usage as a pre-season proxy (opening roster alone has no future usage).
    """
    ranks: dict[int, int] = {}
    for _, g in df.groupby(team_col):
        gg = g.sort_values(score_col, ascending=False).reset_index(drop=True)
        for i, row in gg.iterrows():
            pid = int(row[id_col])
            ranks[pid] = i + 1
    return ranks


def _rank_within_team_eligible(
    df: pd.DataFrame,
    id_col: str,
    team_col: str,
    score_col: str,
    eligible_col: str,
) -> dict[int, int]:
    """Like _rank_within_team, but only rows with eligible_col True receive ranks 1..k.

    Bench / low-minute stints (ineligible for option rank on the prior season) do not appear
    in the ordering — they are omitted here and should map to rank 99 in the caller.

    This matches roster_roles policy: crowding and “who is the #2 option” are starter /
    heavy-minute phenomena; high USG% in 18 mpg does not jump ahead of real rotation players.
    """
    ranks: dict[int, int] = {}
    for _, g in df.groupby(team_col):
        sub = g[g[eligible_col] == True]
        if sub.empty:
            continue
        sub = sub.sort_values(score_col, ascending=False).reset_index(drop=True)
        for i, row in sub.iterrows():
            ranks[int(row[id_col])] = i + 1
    return ranks


def _rank_within_team_by_usage_known(
    df: pd.DataFrame,
    id_col: str,
    team_col: str,
    score_col: str,
) -> dict[int, int]:
    """
    Rank players 1…k among everyone on the team row with finite usage (opening roster snapshot).
    Fallback for role direction when option-eligibility drops a rotation player's rank (99).
    """
    ranks: dict[int, int] = {}
    for _, g in df.groupby(team_col):
        sub = g.copy()
        sub["_scr"] = pd.to_numeric(sub[score_col], errors="coerce")
        sub = sub[sub["_scr"].notna()]
        sub = sub.sort_values("_scr", ascending=False).reset_index(drop=True)
        for rpos, (_, row) in enumerate(sub.iterrows(), start=1):
            ranks[int(row[id_col])] = rpos
    return ranks


def _effective_option_rank(rank_eligible: int, pid: int, floor_map: dict[int, int]) -> int:
    re = int(rank_eligible)
    if re < 99:
        return re
    if int(pid) in floor_map:
        return int(floor_map[int(pid)])
    return 99


# BASE outcomes (this function only)
# Answers: "Given this player's own story (stay vs move, role rank change, context stability,
# uncertainty), what is the default prod/min adjustment and uncertainty?"
#
# Exactly ONE primary label is chosen (ordered if/elif; first match wins).
# Uses only player-level + team-context-stable predicates - not "who else signed."
# Label examples: same_team_stable, changed_team_role_up, new_or_uncertain, ...
#
# OVERLAY outcomes are NOT computed here. They run later in build_player_role_fopc_features
# and *add* extra deltas + extra label tokens (crowding, promoted_alpha). See comments there.

def _build_base_rule(
    *,
    target_roster_incomplete: bool,
    same_team: bool,
    changed_team: bool,
    role_stable: bool,
    role_up: bool,
    role_down: bool,
    team_context_stable: bool,
    high_uncertainty: bool,
    new_player: bool,
) -> RuleOutput:
    if target_roster_incomplete:
        return RuleOutput(0.0, 0.0, 0.0, 0.80, "roster_incomplete_neutral")
    if new_player or high_uncertainty:
        return RuleOutput(-0.03, -0.05, 0.0, 0.60, "new_or_uncertain")
    if same_team and team_context_stable and role_stable:
        return RuleOutput(0.00, 0.00, 0.0, 0.10, "same_team_stable")
    if same_team and role_up:
        return RuleOutput(0.05, 0.04, 0.0, 0.20, "same_team_role_up")
    if same_team and role_down:
        return RuleOutput(-0.06, -0.05, 0.0, 0.25, "same_team_role_down")
    if changed_team and role_stable and team_context_stable:
        return RuleOutput(-0.01, -0.01, 0.0, 0.30, "changed_team_stable_role")
    if changed_team and role_up:
        return RuleOutput(0.04, 0.05, 0.0, 0.35, "changed_team_role_up")
    if changed_team and role_down:
        return RuleOutput(-0.09, -0.07, 0.0, 0.40, "changed_team_role_down")
    return RuleOutput(0.00, 0.00, 0.0, 0.45, "fallback_neutral")

# clip prod/min deltas after base + overlays; keeps adjustments in a bounded band
def _clip(x: float, lo: float, hi: float) -> float:
    return float(np.clip(x, lo, hi))


def _to_risk_level(uncertainty: float) -> int:
    """Map mv_uncertainty (0 = confident, 1 = very unsure) to coarse risk buckets 0-5."""
    if uncertainty < 0.15:
        return 0
    if uncertainty < 0.25:
        return 1
    if uncertainty < 0.35:
        return 2
    if uncertainty < 0.50:
        return 3
    if uncertainty < 0.70:
        return 4
    return 5


def build_player_role_fopc_features(
    target_season: int | str,
    *,
    processed_dir: Path | None = None,
    raw_dir: Path | None = None,
) -> pd.DataFrame:
    """
    Build movement FOPC features for target season (e.g. 2024 using 2023 + opening 2024).

    Pipeline (see comments in-body):
      1) Team-level facts for OVERLAYS only (incoming vs incumbent, crowding, etc.).
      2) Per row: predicates -> BASE rule (_build_base_rule) -> optional OVERLAY adjustments.
      3) mv_rule_label = "base_label|overlay_a|overlay_b|..." (pipe-separated).

    Signed prod/min deltas are mv_prod_delta / mv_mins_delta (injury deltas live in injury FOPC only).
    """
    t = int(str(target_season).strip())
    prev = t - 1
    processed_dir = processed_dir or PROCESSED_DEFAULT
    raw_dir = raw_dir or RAW_DEFAULT

    prev_players = _load_prev_players(prev, processed_dir)
    prev_stints = _load_prev_stints_long(prev, processed_dir)
    prev_teams = _load_prev_teams(prev, processed_dir)
    target_open = _load_target_opening(t, raw_dir, processed_dir)

    target_team_count = int(target_open["team"].nunique())
    # Opening roster must cover all NBA teams; otherwise movement/role inference is unsafe.
    target_roster_incomplete = target_team_count < 30

    # One row per player_id from season rollup (or stint fallback). prev_team = primary team
    # where they logged the most minutes last season.
    base = target_open.merge(
        prev_players,
        on="player_id",
        how="left",
    )
    base["new_player"] = base["prev_team"].isna()
    # .eq(True) maps NaN (new players) to False without pandas downcasting warnings.
    base["eligible_option_rank_on_primary_team"] = base[
        "eligible_option_rank_on_primary_team"
    ].eq(True)

    # Target-team usage context: prefer prior-season **stint on this opening-day team** so a
    # player traded mid-year (Westbrook: big Laker minutes + shorter Clipper stint) is ordered
    # by his real Clipper usage vs Kawhi/PG, not by a Laker-heavy season blend.
    u_tgt_ctx, e_tgt_ctx = _prior_usage_for_target_team_context(base, prev_stints)
    base["prior_usage_for_target_rank"] = u_tgt_ctx
    base["eligible_for_target_option_rank"] = e_tgt_ctx

    # Option rank on previous **primary** team: only **eligible** (starter / heavy-minute)
    # prior-season players get numeric ranks; others treated as unknown (99) downstream.
    prev_rank_map = _rank_within_team_eligible(
        prev_players.assign(team=prev_players["prev_team"]),
        id_col="player_id",
        team_col="team",
        score_col="prior_usage",
        eligible_col="eligible_option_rank_on_primary_team",
    )
    base["prev_option_rank"] = base["player_id"].map(prev_rank_map).fillna(99).astype(int)

    # Projected option rank on the **opening-day** team: usage/eligibility from
    # ``_prior_usage_for_target_team_context`` (stint-on-team when sample is big enough).
    target_rank_df = base[
        [
            "player_id",
            "team",
            "prior_usage_for_target_rank",
            "eligible_for_target_option_rank",
        ]
    ].copy()
    target_rank_df["prior_usage_for_target_rank"] = pd.to_numeric(
        target_rank_df["prior_usage_for_target_rank"], errors="coerce"
    ).fillna(-999.0)
    tgt_rank_map = _rank_within_team_eligible(
        target_rank_df,
        id_col="player_id",
        team_col="team",
        score_col="prior_usage_for_target_rank",
        eligible_col="eligible_for_target_option_rank",
    )
    base["target_option_rank"] = base["player_id"].map(tgt_rank_map).fillna(99).astype(int)

    pp_floor = prev_players.assign(team=prev_players["prev_team"])[
        ["player_id", "team", "prior_usage"]
    ].copy()
    prev_rank_floor_map = _rank_within_team_by_usage_known(
        pp_floor, id_col="player_id", team_col="team", score_col="prior_usage"
    )
    tgt_floor_df = base[["player_id", "team", "prior_usage_for_target_rank"]].copy()
    tgt_rank_floor_map = _rank_within_team_by_usage_known(
        tgt_floor_df,
        id_col="player_id",
        team_col="team",
        score_col="prior_usage_for_target_rank",
    )

    # Team-level lookups
    prev_top3 = prev_teams.set_index("team")["top3_usage_sum"].to_dict()
    target_by_team: dict[str, set[int]] = (
        base.assign(_tn=base["team"].map(_norm_team))
        .groupby("_tn")["player_id"]
        .apply(lambda s: set(_to_int_series(s)))
        .to_dict()
    )
    prev_by_team: dict[str, set[int]] = (
        prev_players.assign(_pt=prev_players["prev_team"].map(_norm_team))
        .groupby("_pt")["player_id"]
        .apply(lambda s: set(_to_int_series(s)))
        .to_dict()
    )
    # Crowding / alpha overlays use the same usage signal as target rank (stint-on-team when
    # available), not raw season blend, so incoming checks match the pecking order story.
    prior_usage_by_pid = base.set_index("player_id")["prior_usage_for_target_rank"].astype(
        float
    ).to_dict()

    # Team-level maps used ONLY by OVERLAY rules (crowding, promoted alpha).
    # Base rule (_build_base_rule) does not read these; it only uses per-player predicates.
    incoming_by_team: dict[str, set[int]] = {}
    incumbents_by_team: dict[str, set[int]] = {}
    projected_top3_by_team: dict[str, float] = {}
    incoming_alpha_by_team: dict[str, bool] = {}
    incumbent_creator_count_by_team: dict[str, int] = {}
    target_has_no_alpha_by_team: dict[str, bool] = {}
    target_weak_creator_core_by_team: dict[str, bool] = {}
    usage_crowding_by_team: dict[str, bool] = {}

    # For each target team: fill the maps above so overlays can ask
    # "did an alpha join?", "is the roster crowded?", "is there no incumbent alpha?", etc.
    for team, tgt_pids in target_by_team.items():
        team_n = _norm_team(team)
        # Incoming players are those in the target team but not in the previous team.
        # Incumbents are those in the target team and the previous team.
        # Projected top 3 usage is the sum of the top 3 usages of the target players.
        prev_pids_same_team = prev_by_team.get(team_n, set())
        incoming = set(tgt_pids) - set(prev_pids_same_team)
        incumbents = set(tgt_pids) & set(prev_pids_same_team)
        incoming_by_team[team_n] = incoming
        incumbents_by_team[team_n] = incumbents

        sub_open = base.loc[base["team"].map(_norm_team) == team_n, :]
        projected_top3 = _projected_top3_usage_for_team(sub_open)
        projected_top3_by_team[team_n] = projected_top3

        incoming_alpha = any(
            float(prior_usage_by_pid.get(pid, np.nan)) >= ALPHA_USAGE for pid in incoming
        )
        incoming_alpha_by_team[team_n] = bool(incoming_alpha)

        incumbent_creator_count = sum(
            1 for pid in incumbents if float(prior_usage_by_pid.get(pid, np.nan)) >= CREATOR_USAGE
        )
        incumbent_creator_count_by_team[team_n] = int(incumbent_creator_count)

        target_alpha_count = sum(
            1 for pid in tgt_pids if float(prior_usage_by_pid.get(pid, np.nan)) >= ALPHA_USAGE
        )
        target_creator_count = sum(
            1 for pid in tgt_pids if float(prior_usage_by_pid.get(pid, np.nan)) >= CREATOR_USAGE
        )
        target_has_no_alpha_by_team[team_n] = target_alpha_count == 0
        target_weak_creator_core_by_team[team_n] = target_creator_count <= 1

        usage_crowding_by_team[team_n] = bool(
            incoming_alpha
            and incumbent_creator_count >= 1
            and projected_top3 >= USAGE_CROWDING_TOP3
        )


   
    # Per-player loop: BASE rule first, then OVERLAYS, then clip, then one output row.

    # Predicates we compute per row (inputs to BASE):
    # Transition: same_team / changed_team / new_player (no prior roster_roles row).
    # Ranks: prev_option_rank vs target_option_rank (1 = highest prior usage on that team).
    # role_up / role_down / role_stable from rank movement (smaller target rank => role up).
    # team_context_stable: |prior-year top3_usage_sum on *this* franchise - projected opening
    # top-3 on the same franchise| <= delta (not old franchise vs new).
    # high_uncertainty: new player, missing prior usage/GP, low prior GP sample, or rank unknown.
    # mv_uncertainty: heuristic [0,1]; higher = less trust (not a calibrated probability).
    # Sentinel: rank 99 = unknown rank (often drives high_uncertainty).
    rows: list[dict[str, object]] = []
    for _, r in base.iterrows():
        pid = int(r["player_id"])
        team = _norm_team(r["team"])
        prev_team = _norm_team(r.get("prev_team"))

        same_team = bool(prev_team and prev_team == team)
        changed_team = bool(prev_team and prev_team != team)
        new_player = bool(r["new_player"])
        prior_usage = float(r["prior_usage"]) if pd.notna(r["prior_usage"]) else np.nan
        # Stint-on-target-team USG when available; else same as season blended. Used for ranks
        # (already in target_option_rank) and alpha/creator overlays so they match pecking order.
        usage_for_target_context = (
            float(r["prior_usage_for_target_rank"])
            if pd.notna(r.get("prior_usage_for_target_rank"))
            else prior_usage
        )
        prior_gp = float(r["prior_gp"]) if pd.notna(r["prior_gp"]) else np.nan
        prev_rank = int(r["prev_option_rank"]) if pd.notna(r["prev_option_rank"]) else 99
        tgt_rank = int(r["target_option_rank"]) if pd.notna(r["target_option_rank"]) else 99

        prev_eff = _effective_option_rank(prev_rank, pid, prev_rank_floor_map)
        tgt_eff = _effective_option_rank(tgt_rank, pid, tgt_rank_floor_map)

        # Role direction: prefer roster_roles-eligible ranks; fall back to “all teammates with USG”.
        role_up = False
        role_down = False
        role_stable = False
        if not new_player and prev_eff < 99 and tgt_eff < 99:
            if tgt_eff <= prev_eff - 1:
                role_up = True
            elif tgt_eff >= prev_eff + 1:
                role_down = True
            else:
                role_stable = True
        elif same_team and not new_player and prev_eff >= 99 and tgt_eff >= 99:
            # Only neutralize movements when neither side resolves (true unknown).
            role_stable = True

        # Same-team incumbent: blended season USG is flat but eligibility reshuffles openings.
        # If full-roster known-USG ranks improve while eligible ranks degrade, prefer the floors.
        if same_team and not new_player:
            drift = (
                abs(float(prior_usage) - float(usage_for_target_context))
                if pd.notna(prior_usage) and pd.notna(usage_for_target_context)
                else np.inf
            )
            pf_r = prev_rank_floor_map.get(pid)
            tf_r = tgt_rank_floor_map.get(pid)
            if (
                drift < USAGE_RANK_CROSSCHECK_ABS
                and pf_r is not None
                and tf_r is not None
                and prev_eff < 99
                and tgt_eff < 99
            ):
                eligible_down = tgt_eff >= prev_eff + 1
                eligible_up = tgt_eff <= prev_eff - 1
                floor_down = tf_r >= pf_r + 1
                floor_up = tf_r <= pf_r - 1
                if eligible_down and floor_up:
                    role_up, role_down, role_stable = True, False, False
                elif eligible_up and floor_down:
                    role_up, role_down, role_stable = False, True, False

        # Changing teams without changing ordinal option slot (#3→#3) as a veteran creator /
        # secondary handler still usually trims shot-creation expectation vs co-star tiers.
        if (
            changed_team
            and not new_player
            and prev_eff == tgt_eff
            and 3 <= int(prev_eff) <= SECOND_SIDE_ROLE_DOWN_RANK_MAX
            and pd.notna(usage_for_target_context)
            and float(usage_for_target_context) < ALPHA_USAGE - 1e-9
            and float(usage_for_target_context) >= CREATOR_USAGE - 1e-9
            and pd.notna(prior_usage)
            and float(prior_usage) < ALPHA_USAGE - 1e-9
            and prev_rank == tgt_rank
            and prev_rank < 99
        ):
            role_up = False
            role_stable = False
            role_down = True

        # YoY aggregate top‑3 similarity on the franchise, OR portable-star path (elite rank
        # unchanged across markets even when YoY sums move from roster churn).
        franchise_prior_top3 = float(prev_top3.get(team, np.nan))
        tgt_top3_usage = float(projected_top3_by_team.get(team, np.nan))
        team_context_stable = bool(
            pd.notna(franchise_prior_top3)
            and pd.notna(tgt_top3_usage)
            and abs(franchise_prior_top3 - tgt_top3_usage) <= TEAM_CONTEXT_STABLE_TOP3_DELTA
        )
        portable_stable_context = bool(
            changed_team
            and role_stable
            and prev_eff <= PORTABLE_TOP_OFFENSE_MAX_RANK
            and tgt_eff <= PORTABLE_TOP_OFFENSE_MAX_RANK
        )
        team_context_stable = team_context_stable or portable_stable_context

        # Uncertainty drivers (prior_gp threshold is sample-size sanity only, not a GP delta).
        high_uncertainty = bool(
            new_player
            or pd.isna(prior_usage)
            or pd.isna(prior_gp)
            or prior_gp < HIGH_UNCERT_MIN_PRIOR_GP
            or tgt_eff >= 99
        )

        # BASE: one primary label (base_rule.label), prod/min deltas, starting uncertainty.
        base_rule = _build_base_rule(
            target_roster_incomplete=target_roster_incomplete,
            same_team=same_team,
            changed_team=changed_team,
            role_stable=role_stable,
            role_up=role_up,
            role_down=role_down,
            team_context_stable=team_context_stable,
            high_uncertainty=high_uncertainty,
            new_player=new_player,
        )
        prod_delta, mins_delta, _ = base_rule.prod, base_rule.mins, base_rule.gp
        gp_delta = 0.0
        uncertainty = base_rule.uncert
        # labels[0] is always the BASE outcome; overlays append more tokens below.
        labels: list[str] = [base_rule.label]

        # OVERLAYS: optional extra adjustments on top of BASE (team composition).
        # Same row can have BASE only, or BASE + crowding, or BASE + promotion, or both.
        # These use incoming_by_team / usage_crowding_by_team / ... computed in the team loop.
        incoming_set = incoming_by_team.get(team, set())
        incumbents_set = incumbents_by_team.get(team, set())
        usage_crowding = usage_crowding_by_team.get(team, False)
        incoming_alpha = incoming_alpha_by_team.get(team, False)
        target_has_no_alpha = target_has_no_alpha_by_team.get(team, False)
        target_weak_creator_core = target_weak_creator_core_by_team.get(team, False)

        is_incoming_player = pid in incoming_set
        is_incumbent = pid in incumbents_set
        is_incoming_alpha = bool(
            is_incoming_player
            and pd.notna(usage_for_target_context)
            and usage_for_target_context >= ALPHA_USAGE
        )
        incoming_creator = bool(
            is_incoming_player
            and pd.notna(usage_for_target_context)
            and usage_for_target_context >= CREATOR_USAGE
        )
        becomes_alpha = bool(changed_team and incoming_creator and target_has_no_alpha)

        # OVERLAY 1 - Crowding: "alpha joins creators" (haircut incumbents + incoming alpha).
        if usage_crowding and not target_roster_incomplete:
            if is_incumbent and tgt_rank == 2:
                prod_delta += -0.07
                mins_delta += -0.03
                labels.append("crowd_rank2")
            elif is_incumbent and tgt_rank == 1:
                prod_delta += -0.04
                mins_delta += -0.02
                labels.append("crowd_rank1")
            elif is_incoming_alpha:
                prod_delta += -0.05
                mins_delta += -0.02
                labels.append("crowd_incoming_alpha")
            elif tgt_rank >= 3:
                prod_delta += -0.02
                mins_delta += -0.03
                labels.append("crowd_depth")

        # OVERLAY 2 - Promotion to alpha: creator lands where no incumbent alpha; bump prod/min.
        if becomes_alpha and not target_roster_incomplete:
            prod_delta += 0.08
            mins_delta += 0.05
            uncertainty = max(0.15, uncertainty - 0.05)
            labels.append("promoted_alpha")
            if target_weak_creator_core:
                prod_delta += 0.03
                mins_delta += 0.02
                labels.append("promoted_alpha_strong")

        # Clip combined BASE+overlay prod/min deltas; GP stays 0 for role FOPC.
        prod_delta = _clip(prod_delta, -0.25, 0.20)
        mins_delta = _clip(mins_delta, -0.20, 0.20)
        uncertainty = _clip(uncertainty, 0.0, 1.0)

        rows.append(
            {
                "PLAYER_ID": pid,
                "player_name": r.get("player_name", ""),
                "target_team": team,
                "previous_team": prev_team if prev_team else pd.NA,
                "same_team": int(same_team),
                "changed_team": int(changed_team),
                "new_player": int(new_player),
                "role_stable": int(role_stable),
                "role_up": int(role_up),
                "role_down": int(role_down),
                "team_context_stable": int(team_context_stable),
                "high_uncertainty": int(high_uncertainty),
                "target_roster_incomplete": int(target_roster_incomplete),
                "incoming_alpha_team": int(incoming_alpha),
                "usage_crowding_team": int(usage_crowding),
                "becomes_alpha": int(becomes_alpha),
                "prev_option_rank": prev_rank if prev_rank < 99 else pd.NA,
                "target_option_rank": tgt_rank if tgt_rank < 99 else pd.NA,
                "prior_usage": prior_usage if pd.notna(prior_usage) else pd.NA,
                "prior_usage_for_target_rank": usage_for_target_context
                if pd.notna(usage_for_target_context)
                else pd.NA,
                "prior_minutes_per_game": r.get("prior_mpg", pd.NA),
                "prior_games_played": prior_gp if pd.notna(prior_gp) else pd.NA,
                "mv_prod_delta": prod_delta,
                "mv_mins_delta": mins_delta,
                # Always 0: role/movement does not adjust games played.
                "mv_gp_delta": gp_delta,
                "mv_uncertainty": uncertainty,
                "movement_risk_level": _to_risk_level(uncertainty),
                # Pipe-separated: base_label [| overlay_label [...]]. Overlays are optional.
                "mv_rule_label": "|".join(labels),
                "target_season": t,
                "previous_season": prev,
            }
        )

    out = pd.DataFrame(rows).sort_values(["target_team", "PLAYER_ID"]).reset_index(drop=True)
    return out


def save_player_role_fopc_features(
    target_season: int | str,
    *,
    processed_dir: Path | None = None,
    raw_dir: Path | None = None,
    out_path: Path | None = None,
) -> Path:
    processed_dir = processed_dir or PROCESSED_DEFAULT
    raw_dir = raw_dir or RAW_DEFAULT
    target = int(str(target_season).strip())
    out = build_player_role_fopc_features(target, processed_dir=processed_dir, raw_dir=raw_dir)
    if out_path is None:
        out_path = processed_dir / f"player_role_fopc_features_{target}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    return out_path


if __name__ == "__main__":
    import sys

    root = Path(__file__).resolve().parents[2]
    processed = root / "data" / "processed"
    raw = root / "data" / "raw"
    target = int(sys.argv[1]) if len(sys.argv) > 1 else 2024

    out_file = save_player_role_fopc_features(
        target,
        processed_dir=processed,
        raw_dir=raw,
    )
    print(f"Saved player role FOPC features -> {out_file}")
