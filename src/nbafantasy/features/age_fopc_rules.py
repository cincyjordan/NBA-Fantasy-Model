"""
First-order predicate calculus (FOPC) rules for NBA player age-based production and minutes adjustment.

Reads season_level_dataset_*.csv and a player master with birth dates, emits one row per player
with age_* columns joinable to the modeling dataset (same pattern as injury_fopc_rules).

Player master: data/processed/player_master.csv (preferred) with PLAYER_ID and BIRTHDATE
(or BIRTH_DATE). Falls back to players.csv only if it contains a birth-date column.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


# Match nbafantasy.modeling.build_dataset recency weighting for fantasy_pts_per_minute_prior
RECENCY_DECAY = 0.7

SEASON_AS_OF_MONTH = 10
SEASON_AS_OF_DAY = 1

# Peak vs prior: sustained if prior >= (1 - PEAK_DECLINE_MAX_FRAC) * peak
PEAK_DECLINE_MAX_FRAC = 0.10

DURABILITY_GP_THRESHOLD = 60.0
DURABILITY_SEASONS = 3

ELITE_FPPM_PERCENTILE = 75.0


# ---------------------------------------------------------------------------
# Age-band predicates (FOPC): truth from integer age at season context
# ---------------------------------------------------------------------------


def IsYoung(age: int) -> bool:
    """FOPC: IsYoung(player) ≡ age ∈ [19, 23]."""
    return 19 <= age <= 23


def IsDeveloping(age: int) -> bool:
    """FOPC: IsDeveloping(player) ≡ age ∈ [24, 26]."""
    return 24 <= age <= 26


def IsPrime(age: int) -> bool:
    """FOPC: IsPrime(player) ≡ age ∈ [27, 30]."""
    return 27 <= age <= 30


def IsAgingPrime(age: int) -> bool:
    """FOPC: IsAgingPrime(player) ≡ age ∈ [31, 33]."""
    return 31 <= age <= 33


def IsVeteran(age: int) -> bool:
    """FOPC: IsVeteran(player) ≡ age ∈ [34, 36]."""
    return 34 <= age <= 36


def IsElderStatesman(age: int) -> bool:
    """FOPC: IsElderStatesman(player) ≡ age ≥ 37."""
    return age >= 37


def age_stage_ord_from_age(age: int) -> int:
    """Ordered stage 1..6; younger than 19 treated as Young (1)."""
    if age < 19:
        return 1
    if IsYoung(age):
        return 1
    if IsDeveloping(age):
        return 2
    if IsPrime(age):
        return 3
    if IsAgingPrime(age):
        return 4
    if IsVeteran(age):
        return 5
    if IsElderStatesman(age):
        return 6
    # Fallback (should not hit if age >= 37 covered)
    return 6


def _stage_label(age: int) -> str:
    o = age_stage_ord_from_age(age)
    return {1: "young", 2: "developing", 3: "prime", 4: "aging_prime", 5: "veteran", 6: "elder"}[o]


# ---------------------------------------------------------------------------
# Elite aging predicates
# ---------------------------------------------------------------------------


def HasSustainedEfficiency(
    fppm_prior: float,
    season_fppm_by_year: dict[str, float],
    min_seasons: int = 3,
) -> bool:
    """
    True if fantasy_pts_per_minute_prior has not declined more than 10% from peak fppm
    across the player's seasons in the dataset, and at least min_seasons seasons have data.
    """
    vals = [v for v in season_fppm_by_year.values() if v is not None and np.isfinite(v) and v > 0]
    if len(vals) < min_seasons:
        return False
    peak = max(vals)
    if peak <= 0 or not np.isfinite(fppm_prior) or fppm_prior <= 0:
        return False
    decline_frac = (peak - fppm_prior) / peak
    return decline_frac <= PEAK_DECLINE_MAX_FRAC


def HasDurabilityTrack(
    games_played_by_year: dict[str, float],
    target_season_end_year: int,
    n_seasons: int = DURABILITY_SEASONS,
    threshold: float = DURABILITY_GP_THRESHOLD,
) -> bool:
    """True if mean GP over the n seasons immediately before target_season_end_year exceeds threshold."""
    years = [str(target_season_end_year - n_seasons + i) for i in range(n_seasons)]
    gps = []
    for y in years:
        if y not in games_played_by_year:
            return False
        g = games_played_by_year[y]
        if g is None or not np.isfinite(g):
            return False
        gps.append(float(g))
    return float(np.mean(gps)) > threshold


def HasSkillBasedProduction(
    fppm_prior: float,
    age_stage_key: str,
    cohort_fppm_by_stage: dict[str, np.ndarray],
) -> bool:
    """Proxy: fppm_prior above ELITE_FPPM_PERCENTILE of peers in the same age stage."""
    arr = cohort_fppm_by_stage.get(age_stage_key)
    if arr is None or len(arr) == 0:
        return False
    q = float(np.percentile(arr, ELITE_FPPM_PERCENTILE))
    return np.isfinite(fppm_prior) and fppm_prior > q


def IsEliteAger(
    age: int,
    sustained: bool,
    durable: bool,
    skill: bool,
) -> bool:
    """Elite ager: aging band + all three elite predicates."""
    band = IsAgingPrime(age) or IsVeteran(age) or IsElderStatesman(age)
    return band and sustained and durable and skill


# ---------------------------------------------------------------------------
# Rule outputs
# ---------------------------------------------------------------------------


def _deltas_and_risk(age: int, elite: bool) -> tuple[float, float, int, int]:
    """
    Returns (age_production_delta, age_minutes_delta, age_gp_delta, age_risk_level).
    age_gp_delta is always 0.
    """
    y = IsYoung(age)
    d = IsDeveloping(age)
    p = IsPrime(age)
    ap = IsAgingPrime(age)
    v = IsVeteran(age)
    e = IsElderStatesman(age)

    risk = 0
    prod = 0.0
    mins = 0.0

    if y or (age < 19):
        prod, mins = 0.05, 0.04
        risk = 0
    elif d:
        prod, mins = 0.03, 0.02
        risk = 0
    elif p:
        prod, mins = 0.0, 0.0
        risk = 0
    elif ap:
        if elite:
            prod, mins = -0.01, -0.03
            risk = 1
        else:
            prod, mins = -0.05, -0.05
            risk = 2
    elif v:
        if elite:
            prod, mins = -0.03, -0.05
            risk = 2
        else:
            prod, mins = -0.10, -0.10
            risk = 3
    elif e:
        if elite:
            prod, mins = -0.06, -0.08
            risk = 3
        else:
            prod, mins = -0.18, -0.18
            risk = 5
    else:
        # Should not occur for sensible ages
        prod, mins = 0.0, 0.0
        risk = 0

    return prod, mins, 0, risk


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------


def _season_as_of_date(target_season_end_year: int) -> date:
    """NBA season start context: Oct 1 of calendar year (target - 1)."""
    return date(target_season_end_year - 1, SEASON_AS_OF_MONTH, SEASON_AS_OF_DAY)


def _age_on_date(birth: pd.Timestamp, as_of: date) -> int:
    b = birth.date() if hasattr(birth, "date") else birth
    age = as_of.year - b.year
    if (as_of.month, as_of.day) < (b.month, b.day):
        age -= 1
    return int(age)


def load_all_seasons(processed_dir: Path) -> dict[str, pd.DataFrame]:
    """Load season_level_dataset_{year}.csv keyed by year string."""
    out: dict[str, pd.DataFrame] = {}
    for path in sorted(processed_dir.glob("season_level_dataset_*.csv")):
        stem = path.stem.replace("season_level_dataset_", "")
        df = pd.read_csv(path)
        if "total_minutes" in df.columns:
            df = df[df["total_minutes"] > 0].copy()
        out[stem] = df
    return out


def weighted_prior_stats(
    player_id: int,
    seasons_dict: dict[str, pd.DataFrame],
    prior_years: list[str],
    target_year: int,
) -> tuple[float, float, float] | None:
    """Recency-weighted (gp, mpg, fppm) across prior_years (same logic as nbafantasy.modeling.build_dataset)."""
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
        w = RECENCY_DECAY ** (years_ago - 1)
        total_w += w
        w_gp += row["games_played"] * w
        w_mpg += row["minutes_per_game"] * w
        w_fppm += row["fantasy_pts_per_minute"] * w
    if total_w == 0:
        return None
    return (w_gp / total_w, w_mpg / total_w, w_fppm / total_w)


def load_player_master(processed_dir: Path, master_path: Path | None = None) -> pd.DataFrame:
    """
    Load PLAYER_ID + birth date. Tries master_path, then player_master.csv, then players.csv
    (only if a birth-date column is present).
    """
    candidates: list[Path] = []
    if master_path is not None:
        candidates.append(Path(master_path))
    candidates.append(processed_dir / "player_master.csv")
    candidates.append(processed_dir / "players.csv")

    birth_aliases = ("BIRTHDATE", "BIRTH_DATE", "birthdate", "BIRTHDAY")

    for p in candidates:
        if not p.exists():
            continue
        df = pd.read_csv(p)
        if "PLAYER_ID" not in df.columns:
            continue
        birth_col = next((c for c in birth_aliases if c in df.columns), None)
        if birth_col is None:
            continue
        out = df[["PLAYER_ID", birth_col]].copy()
        out = out.rename(columns={birth_col: "BIRTHDATE"})
        out["BIRTHDATE"] = pd.to_datetime(out["BIRTHDATE"], errors="coerce")
        out = out.dropna(subset=["BIRTHDATE", "PLAYER_ID"])
        out["PLAYER_ID"] = pd.to_numeric(out["PLAYER_ID"], errors="coerce").astype(int)
        name_col = "PLAYER_NAME" if "PLAYER_NAME" in df.columns else None
        if name_col:
            names = df[["PLAYER_ID", name_col]].drop_duplicates("PLAYER_ID")
            out = out.merge(names, on="PLAYER_ID", how="left")
        return out.drop_duplicates(subset=["PLAYER_ID"], keep="first")

    return pd.DataFrame(columns=["PLAYER_ID", "BIRTHDATE"])


def build_age_fopc_features(
    target_season_end_year: int,
    processed_dir: str | Path,
    master_path: str | Path | None = None,
) -> pd.DataFrame:
    """
    One row per player in season_level_dataset_{target_season_end_year - 1} with birth date in master.

    Columns: PLAYER_ID, PLAYER_NAME, age, age_stage_ord, age_production_delta, age_minutes_delta,
    age_gp_delta, age_risk_level, age_is_elite_ager. (Injury deltas are injury_fopc_* columns;
    modeling keeps age + role signed deltas in separate features.)
    """
    processed_dir = Path(processed_dir)
    seasons = load_all_seasons(processed_dir)
    if not seasons:
        return pd.DataFrame(
            columns=[
                "PLAYER_ID",
                "PLAYER_NAME",
                "age",
                "age_stage_ord",
                "age_production_delta",
                "age_minutes_delta",
                "age_gp_delta",
                "age_risk_level",
                "age_is_elite_ager",
            ]
        )

    roster_year = str(target_season_end_year - 1)
    roster_df = seasons.get(roster_year)
    if roster_df is None:
        return pd.DataFrame(
            columns=[
                "PLAYER_ID",
                "PLAYER_NAME",
                "age",
                "age_stage_ord",
                "age_production_delta",
                "age_minutes_delta",
                "age_gp_delta",
                "age_risk_level",
                "age_is_elite_ager",
            ]
        )

    master = load_player_master(processed_dir, Path(master_path) if master_path else None)
    if master.empty:
        return pd.DataFrame(
            columns=[
                "PLAYER_ID",
                "PLAYER_NAME",
                "age",
                "age_stage_ord",
                "age_production_delta",
                "age_minutes_delta",
                "age_gp_delta",
                "age_risk_level",
                "age_is_elite_ager",
            ]
        )

    as_of = _season_as_of_date(target_season_end_year)
    year_list = sorted(seasons.keys(), key=int)
    prior_years = [y for y in year_list if int(y) < target_season_end_year]

    # Cohort: players on roster with age + fppm_prior for percentile-by-stage
    cohort_rows: list[dict] = []
    pid_list = roster_df["PLAYER_ID"].unique()

    for pid in pid_list:
        mrow = master[master["PLAYER_ID"] == pid]
        if mrow.empty:
            continue
        birth = mrow.iloc[0]["BIRTHDATE"]
        age = _age_on_date(birth, as_of)
        prior = weighted_prior_stats(int(pid), seasons, prior_years, target_season_end_year)
        if prior is None:
            continue
        _, _, fppm_prior = prior
        stage_key = _stage_label(age)
        cohort_rows.append(
            {"PLAYER_ID": int(pid), "age": age, "stage_key": stage_key, "fppm_prior": fppm_prior}
        )

    cohort_df = pd.DataFrame(cohort_rows)
    cohort_fppm_by_stage: dict[str, np.ndarray] = {}
    if not cohort_df.empty:
        for sk, g in cohort_df.groupby("stage_key"):
            cohort_fppm_by_stage[sk] = g["fppm_prior"].astype(float).values

    rows_out: list[dict] = []
    for _, r in roster_df.iterrows():
        pid = int(r["PLAYER_ID"])
        pname = r.get("PLAYER_NAME", "")
        mrow = master[master["PLAYER_ID"] == pid]
        if mrow.empty:
            continue
        birth = mrow.iloc[0]["BIRTHDATE"]
        age = _age_on_date(birth, as_of)

        season_fppm: dict[str, float] = {}
        games_by_year: dict[str, float] = {}
        for y, sdf in seasons.items():
            if int(y) >= target_season_end_year:
                continue
            hit = sdf[sdf["PLAYER_ID"] == pid]
            if hit.empty:
                continue
            row = hit.iloc[0]
            fp = row.get("fantasy_pts_per_minute")
            gp = row.get("games_played")
            if fp is not None and np.isfinite(fp):
                season_fppm[y] = float(fp)
            if gp is not None and np.isfinite(gp):
                games_by_year[y] = float(gp)

        prior = weighted_prior_stats(pid, seasons, prior_years, target_season_end_year)
        if prior is None:
            continue
        _, _, fppm_prior = prior

        stage_key = _stage_label(age)
        sustained = HasSustainedEfficiency(fppm_prior, season_fppm)
        durable = HasDurabilityTrack(games_by_year, target_season_end_year)
        skill = HasSkillBasedProduction(fppm_prior, stage_key, cohort_fppm_by_stage)
        elite = int(IsEliteAger(age, sustained, durable, skill))

        prod_d, mins_d, gp_d, risk = _deltas_and_risk(age, bool(elite))
        stage_ord = age_stage_ord_from_age(age)

        rows_out.append(
            {
                "PLAYER_ID": pid,
                "PLAYER_NAME": pname,
                "age": age,
                "age_stage_ord": stage_ord,
                "age_production_delta": prod_d,
                "age_minutes_delta": mins_d,
                "age_gp_delta": gp_d,
                "age_risk_level": risk,
                "age_is_elite_ager": elite,
            }
        )

    return pd.DataFrame(rows_out)


def write_age_fopc_features_csv(
    target_season_end_year: int,
    processed_dir: str | Path,
    out_path: str | Path | None = None,
    master_path: str | Path | None = None,
) -> Path:
    """Build features and write ``age_fopc_features_{season}.csv`` (season = target_season_end_year)."""
    processed_dir = Path(processed_dir)
    df = build_age_fopc_features(target_season_end_year, processed_dir, master_path=master_path)
    df["season"] = int(target_season_end_year)
    out = Path(out_path) if out_path else (
        processed_dir / f"age_fopc_features_{target_season_end_year}.csv"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from nbafantasy.paths import REPO_ROOT as root
    processed_dir = root / "data" / "processed"
    ty = int(sys.argv[1]) if len(sys.argv) > 1 else 2024
    outp = write_age_fopc_features_csv(ty, processed_dir)
    print(f"Wrote {outp} ({len(pd.read_csv(outp))} rows) for target season end year {ty}")
