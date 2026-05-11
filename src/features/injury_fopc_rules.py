"""
First-order predicate calculus (FOPC) rules for injury impact on production, minutes, and missed games.

Predicates and rules are implemented so an ML model can use their outputs as features.
Rule outputs are signed deltas (production/minutes cuts are negative; extra_miss is positive).

Notation (FOPC-style):
  - PlacedOnIL(player, date, team, notes): player was placed on IL on date with notes.
  - OffSeason(date): date falls in off-season (Jun–Sep).
  - InSeason(date): date falls in-season (Oct–May).
  - NearTrainingCamp(date): date is late summer / training camp (Aug 15 – Oct 15).
  - PreSeasonRelevant(date): date is before season starts (Jun 1 – Oct 19) – known at draft time.
  - Surgery(notes): notes indicate a procedure/surgery.
  - Severe(notes): notes indicate season-ending or high-severity (e.g. out for season, ACL, Achilles).
  - Returned(player, after_date): player was later activated from IL after after_date.

For pre-season fantasy prediction: only off-season/training-camp/pre-season injuries are used.
Historical data (e.g. 2018–2023) informs rule calibration; features use events within one season
prior to the target season (no events more than a season old).

Risk scale (1–5): near-zero, low, moderate, high, without uncertainty.

Key logic:
  - Non-soft tissue: prior in-season → Level 1 (virtually zero); at/near training camp → Level 2–3 by severity.
  - Soft tissue (ankle/knee/hamstring sprains/tears): apply severity/procedure logic.
  - Season-ending WITHOUT procedure (e.g. hamstring): Level 3; WITH procedure depends on type.
  - Achilles: Level 5. ACL/similar: procedure early → Level 5; Sept/Oct → Level 4.
"""

import re
from datetime import datetime
from pathlib import Path
import pandas as pd
import numpy as np


# ---------------------------------------------------------------------------
# Constants: NBA calendar (approximate)
# ---------------------------------------------------------------------------
TRAINING_CAMP_START_MONTH = 8
TRAINING_CAMP_START_DAY = 15
TRAINING_CAMP_END_MONTH = 10
TRAINING_CAMP_END_DAY = 15
OFF_SEASON_MONTHS = {6, 7, 8, 9}  # Jun–Sep
IN_SEASON_MONTHS = {10, 11, 12, 1, 2, 3, 4, 5}  # Oct–May

# Severity keywords
SEASON_ENDING_PHRASES = [
    "out for season",
    "out indefinitely",
    "out for the season",
]
MAJOR_PROCEDURE_KEYWORDS = [
    "acl", "achilles", "patellar tendon", "torn meniscus",
    "surgery to repair", "surgery on", "arthroscopic surgery",
]
SURGERY_KEYWORDS = ["surgery", "arthroscopic", "repair"]

# Risk scale 0–5: canonical signed deltas (production/minutes negative = headwind; extra_miss positive).
NON_SOFT_TISSUE_FULL_HEAL_MIN_DAYS = 120

RISK_LEVEL_DELTAS = {
    0: (0.0, 0.0, 0.0),
    1: (-0.05, -0.08, 0.10),
    2: (-0.18, -0.22, 0.25),
    3: (-0.42, -0.48, 0.52),
    4: (-0.68, -0.72, 0.75),
    5: (-0.92, -0.95, 0.96),
}


def _parse_date(s: str) -> datetime | None:
    try:
        return pd.to_datetime(s).to_pydatetime()
    except Exception:
        return None




# ---------------------------------------------------------------------------
# Predicates (FOPC: truth over entities)
# ---------------------------------------------------------------------------

def _month_day(d) -> tuple[int, int]:
    """Month and day from datetime or pd.Timestamp."""
    if hasattr(d, "month") and hasattr(d, "day"):
        return d.month, d.day
    return 0, 0


def OffSeason(date: datetime | pd.Timestamp) -> bool:
    """FOPC: OffSeason(d) ≡ month(d) ∈ {6,7,8,9}."""
    m, _ = _month_day(date)
    return m in OFF_SEASON_MONTHS


def InSeason(date: datetime | pd.Timestamp) -> bool:
    """FOPC: InSeason(d) ≡ month(d) ∈ {10,11,12,1,2,3,4,5}."""
    m, _ = _month_day(date)
    return m in IN_SEASON_MONTHS


def NearTrainingCamp(date: datetime | pd.Timestamp) -> bool:
    """FOPC: NearTrainingCamp(d) ≡ (Aug 15 ≤ d ≤ Oct 15)."""
    m, day = _month_day(date)
    if m == 8:
        return day >= TRAINING_CAMP_START_DAY
    if m == 9:
        return True
    if m == 10:
        return day <= TRAINING_CAMP_END_DAY
    return False


# Pre-season window: known before season opener (~Oct 20). NBA season typically starts mid-Oct.
PRE_SEASON_END_DAY = 19


def preseason_prediction_reference_ts(target_season_end_year: int) -> pd.Timestamp:
    """Draft-time cutoff for preseason features: Oct PRE_SEASON_END_DAY of ``target_season_end_year``."""
    return pd.Timestamp(year=int(target_season_end_year), month=10, day=PRE_SEASON_END_DAY)


def PreSeasonRelevant(date: datetime | pd.Timestamp) -> bool:
    """FOPC: PreSeasonRelevant(d) ≡ d is before season starts (Jun 1 – Oct 19)."""
    m, day = _month_day(date)
    if m in {6, 7, 8, 9}:
        return True
    if m == 10:
        return day <= PRE_SEASON_END_DAY
    return False


def Surgery(notes: str) -> bool:
    """FOPC: Surgery(n) ≡ n mentions surgery/procedure."""
    if not notes or not isinstance(notes, str):
        return False
    n = notes.lower()
    return any(k in n for k in SURGERY_KEYWORDS)


def Severe(notes: str) -> bool:
    """FOPC: Severe(n) ≡ n indicates season-ending or major procedure."""
    if not notes or not isinstance(notes, str):
        return False
    n = notes.lower()
    if any(p in n for p in SEASON_ENDING_PHRASES):
        return True
    return any(k in n for k in MAJOR_PROCEDURE_KEYWORDS)


def Achilles(notes: str) -> bool:
    """Notes mention Achilles (one of the most severe sports injuries)."""
    if not notes or not isinstance(notes, str):
        return False
    return "achilles" in notes.lower()


def ACL_or_similar(notes: str) -> bool:
    """Notes mention ACL, patellar tendon, torn meniscus (9–12 month recovery)."""
    if not notes or not isinstance(notes, str):
        return False
    n = notes.lower()
    return any(k in n for k in ["acl", "patellar tendon", "torn meniscus"])


def NonSoftTissue(notes: str) -> bool:
    """
    Notes indicate non-soft tissue: fractures, shin/bone injuries.
    These (fractures, shin) typically heal fully and should not affect the next season.
    Low risk even if season-ending or procedure.
    """
    if not notes or not isinstance(notes, str):
        return False
    n = notes.lower()
    return any(k in n for k in [
        "fracture", "fractured", "broken", "shin",
        "tibia", "fibula",
    ])


def PlacedOnIL(notes: str) -> bool:
    """True if this row is a 'placed on IL' event (not activation)."""
    if not notes or not isinstance(notes, str):
        return False
    return "placed on IL" in notes and "activated from IL" not in notes


# ---------------------------------------------------------------------------
# Load and parse injury CSV into structured facts
# ---------------------------------------------------------------------------

def _normalize_player_name(name: str) -> str:
    """Strip bullet and whitespace for matching."""
    if pd.isna(name) or not name:
        return ""
    s = str(name).strip()
    if s.startswith("•"):
        s = s[1:].strip()
    return s


def load_injury_facts(csv_path: str | Path) -> pd.DataFrame:
    """
    Load prosportstransactions-style CSV and derive FOPC-relevant columns.
    Each row is one event; for 'placed on IL' we get player from Relinquished and date/team/notes.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Injury CSV not found: {path}")
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"])

    # Build a row per "placed on IL" event with player = Relinquished
    placed = df[df["Notes"].fillna("").str.contains("placed on IL", case=False, na=False)].copy()
    placed = placed[~placed["Notes"].fillna("").str.contains("activated from IL", case=False, na=False)]
    placed["player"] = placed["Relinquished"].map(_normalize_player_name)
    placed = placed[placed["player"].str.len() > 0].copy()

    placed["date"] = placed["Date"]
    placed["team"] = placed["Team"]
    placed["notes"] = placed["Notes"].fillna("")
    placed["off_season"] = placed["date"].apply(OffSeason)
    placed["in_season"] = placed["date"].apply(InSeason)
    placed["near_training_camp"] = placed["date"].apply(NearTrainingCamp)
    placed["has_surgery"] = placed["notes"].apply(Surgery)
    placed["severe"] = placed["notes"].apply(Severe)

    activations = df[df["Notes"].fillna("").str.contains("activated from IL", case=False, na=False)].copy()
    activations["player"] = activations["Acquired"].map(_normalize_player_name)
    activations["act_date"] = pd.to_datetime(activations["Date"])
    activations = activations.rename(columns={"Team": "team"})[["player", "team", "act_date"]]

    days_missed: list[float | None] = []
    games_missed: list[float | None] = []
    activation_found: list[bool] = []
    for _, row in placed.iterrows():
        p, t, d0 = row["player"], row["team"], row["date"]
        sub = activations[
            (activations["player"] == p)
            & (activations["team"] == t)
            & (activations["act_date"] > d0)
        ]
        if sub.empty:
            days_missed.append(None)
            games_missed.append(None)
            activation_found.append(False)
        else:
            act_date = sub["act_date"].min()
            dm = int((pd.Timestamp(act_date) - pd.Timestamp(d0)).days)
            days_missed.append(float(dm))
            games_missed.append(float(round(dm / 3.5)))
            activation_found.append(True)

    placed["days_missed"] = days_missed
    placed["games_missed"] = games_missed
    placed["activation_found"] = activation_found
    placed["returned"] = placed["activation_found"]

    return placed[
        [
            "player",
            "team",
            "date",
            "notes",
            "off_season",
            "in_season",
            "near_training_camp",
            "has_surgery",
            "severe",
            "returned",
            "days_missed",
            "games_missed",
            "activation_found",
        ]
    ]


# ---------------------------------------------------------------------------
# Player ID mapping from game_level_dataset CSVs (for marrying with game logs)
# ---------------------------------------------------------------------------

def build_player_id_mapping(processed_dir: str | Path) -> pd.DataFrame:
    """
    Build PLAYER_NAME -> PLAYER_ID from all game_level_dataset_*.csv in processed_dir.
    Returns a dataframe with columns PLAYER_NAME, PLAYER_ID (one row per unique player).
    """
    processed_dir = Path(processed_dir)
    mapping = []
    for path in sorted(processed_dir.glob("game_level_dataset_*.csv")):
        try:
            df = pd.read_csv(path, usecols=["PLAYER_ID", "PLAYER_NAME"])
        except ValueError:
            try:
                df = pd.read_csv(path, usecols=["Player_ID", "PLAYER_NAME"]).rename(
                    columns={"Player_ID": "PLAYER_ID"}
                )
            except Exception:
                continue
        mapping.append(df)
    if not mapping:
        return pd.DataFrame(columns=["PLAYER_NAME", "PLAYER_ID"])
    combined = pd.concat(mapping, ignore_index=True).drop_duplicates(subset=["PLAYER_ID"])
    return combined[["PLAYER_NAME", "PLAYER_ID"]]


def _normalize_name_for_match(name: str) -> list[str]:
    """Return candidate strings for matching injury name to game log PLAYER_NAME."""
    if not name or pd.isna(name):
        return []
    s = str(name).strip()
    if s.startswith("•"):
        s = s[1:].strip()
    candidates = [s]
    # Without parenthetical suffix, e.g. "John Collins (Martin)" -> "John Collins"
    if " (" in s and ")" in s:
        base = s.split(" (")[0].strip()
        if base:
            candidates.append(base)
    # Primary name before " / ", e.g. "Raulzinho Neto / Raul Neto" -> "Raulzinho Neto"
    if " / " in s:
        candidates.append(s.split(" / ")[0].strip())
    return candidates


def add_player_ids_to_facts(facts_df: pd.DataFrame, mapping_df: pd.DataFrame) -> pd.DataFrame:
    """
    Add PLAYER_ID to injury facts by matching 'player' to mapping PLAYER_NAME.
    Uses exact match first, then candidates from _normalize_name_for_match.
    """
    name_to_id = dict(zip(mapping_df["PLAYER_NAME"].astype(str), mapping_df["PLAYER_ID"]))
    player_ids = []
    for name in facts_df["player"]:
        pid = None
        for cand in _normalize_name_for_match(name):
            pid = name_to_id.get(cand)
            if pid is not None:
                break
        player_ids.append(pid)
    out = facts_df.copy()
    out["PLAYER_ID"] = player_ids
    return out


# ---------------------------------------------------------------------------
# FOPC rules → probability outputs for ML
# ---------------------------------------------------------------------------

def rule_probabilities(row: pd.Series) -> tuple[float, float, float, int]:
    """
    Apply FOPC rules; return (production_delta, minutes_delta, extra_miss, risk_level 0–5).
    Deltas are signed; extra_miss is a positive availability-penalty term.

    Key logic:
      - Season-ending WITHOUT procedure (e.g. hamstring "out for season"): Level 3 (moderate),
        NOT same as procedure.
      - Achilles (any procedure): Level 5 (most severe sports injury).
      - ACL/similar procedure early in prior season (Jan–Aug): Level 5 (9–12 month recovery,
        9 months from Jan = Oct = season start).
      - ACL/similar procedure Sept/Oct: Level 4 (slightly less – 9 months = June/July,
        further along by season start).
    """
    off = row.get("off_season", False)
    inc = row.get("in_season", False)
    near_camp = row.get("near_training_camp", False)
    surgery = row.get("has_surgery", False)
    severe = row.get("severe", False)
    returned = row.get("returned", False)
    notes = row.get("notes", "") or ""
    date = row.get("date")
    month = pd.to_datetime(date).month if date is not None else 0
    achilles = Achilles(notes)
    acl_or_similar = ACL_or_similar(notes)
    non_soft_tissue = NonSoftTissue(notes)

    # Non-soft tissue (bone/shin/fracture): after enough calendar time before the Oct draft cutoff,
    # no fantasy carryover (even with surgery mentions in text).
    if non_soft_tissue:
        elapsed = row.get("_days_from_injury_event_to_ps_ref")
        if elapsed is not None and pd.notna(elapsed):
            try:
                if float(elapsed) >= float(NON_SOFT_TISSUE_FULL_HEAL_MIN_DAYS):
                    return (0.0, 0.0, 0.0, 0)
            except (TypeError, ValueError):
                pass
        # Still-recent NST (typically current-year summer / camp only; prior Oct–May NST clears via rule above).
        if inc:
            level = 1  # unreachable for normal calendars once filtered, kept as fallback
        else:
            level = 3 if (severe or surgery) else 2
        dlt = RISK_LEVEL_DELTAS[level]
        return (float(dlt[0]), float(dlt[1]), float(dlt[2]), level)

    level = 1  # default near-zero

    if off and near_camp and surgery:
        if achilles:
            level = 5  # Achilles: most severe sports injury
        elif acl_or_similar:
            # Sept/Oct procedure: 9 months = June/July next year, slightly less effect on next season
            # Aug procedure: 9 months = May, still high impact
            level = 4 if month in {9, 10} else 5
        else:
            level = 4
    elif off and surgery and not near_camp:
        level = 3
    elif off and not surgery and near_camp:
        level = 3
    elif inc and severe and returned:
        if surgery:
            level = 4 if achilles else 4
        else:
            # Prior in-season severe, no procedure, returned: healed, no carryover; risk = 0
            # (e.g. Tyler Herro Jan Achilles; no new injury news at/near training camp/October)
            level = 0
    elif inc and severe and not returned:
        # Season-ending WITHOUT procedure: moderate (e.g. Zion hamstring) – not same as procedure
        if not surgery:
            level = 3
        else:
            if achilles:
                level = 5  # Achilles: most severe, always certain impact
            elif acl_or_similar:
                # ACL ~9–12 month recovery. Procedure early (Jan–May): 9 mo = Oct–Feb → bad for next season (5).
                # Procedure late prior season (Oct–Nov): 9 mo = July–Aug → slightly less (4).
                level = 4 if month in {10, 11} else 5
            else:
                level = 4
    elif inc and not severe and returned:
        level = 1
    elif inc and not severe and not returned:
        level = 2

    dlt = RISK_LEVEL_DELTAS[level]
    return (float(dlt[0]), float(dlt[1]), float(dlt[2]), level)


def add_rule_probabilities_to_facts(
    facts_df: pd.DataFrame,
    target_season_end_year: int,
) -> pd.DataFrame:
    """Add production_delta, minutes_delta, extra_miss, risk_level (0–5) to facts."""
    facts_df = facts_df.copy()
    ref = preseason_prediction_reference_ts(target_season_end_year)
    ev = pd.to_datetime(facts_df["date"])
    facts_df["_days_from_injury_event_to_ps_ref"] = (ref - ev).dt.days.astype(float)

    probs = facts_df.apply(rule_probabilities, axis=1)
    facts_df["production_delta"] = [p[0] for p in probs]
    facts_df["minutes_delta"] = [p[1] for p in probs]
    facts_df["extra_miss"] = [p[2] for p in probs]
    facts_df["risk_level"] = [p[3] for p in probs]
    return facts_df.drop(columns=["_days_from_injury_event_to_ps_ref"], errors="ignore")


# ---------------------------------------------------------------------------
# Filters for full-season pre-season prediction
# ---------------------------------------------------------------------------

def filter_for_preseason_prediction(
    facts_df: pd.DataFrame,
    target_season_end_year: int,
) -> pd.DataFrame:
    """
    Keep only events that may affect the upcoming season, within one season prior.

    Includes:
      1. Pre-season events (Jun 1 – Oct 19): off-season, training camp, pre-season.
         Known before season starts. Window: year == target_season_end_year.
      2. Prior in-season severe/surgery events: ACL, Achilles, surgery, etc. These
         can affect the next season. Mild injuries (e.g. ankle sprain) are excluded
         unless re-aggravated or surgically treated in pre-season.
         Window: prior season = Oct (Y-1) through May Y.

    Excludes:
      - Mild in-season injuries (e.g. ankle sprain with no procedure).
      - Events more than one season old.
    """
    dt = pd.to_datetime(facts_df["date"])
    year, month = dt.dt.year, dt.dt.month
    pre_season = facts_df["date"].apply(PreSeasonRelevant)
    in_season = facts_df["in_season"]
    severe_or_surgery = facts_df["severe"] | facts_df["has_surgery"]

    Y = target_season_end_year
    # Pre-season window: Jun 1 – Oct 19 of target year (off-season before that season)
    pre_season_window = (year == Y) & pre_season
    # Prior in-season window: Oct (Y-1) – May Y (only severe/surgery)
    prior_inseason = (
        ((year == Y - 1) & (month >= 10)) | ((year == Y) & (month <= 5))
    ) & in_season & severe_or_surgery

    mask = pre_season_window | prior_inseason
    return facts_df[mask].copy()


# ---------------------------------------------------------------------------
# Aggregate per player for ML features (single output file)
# ---------------------------------------------------------------------------

def build_injury_rule_features(
    csv_path: str | Path,
    target_season_end_year: int,
    processed_dir: str | Path | None = None,
) -> pd.DataFrame:
    """
    Load injury CSV, filter to pre-season-relevant events within one season prior,
    apply FOPC rules, and aggregate per player. Outputs a single player-level file.

    Returns a dataframe (one row per player) with columns including:
      - PLAYER_ID, season
      - injury_production_delta, injury_minutes_delta, injury_extra_miss (means over qualifying events)
      - max_risk_level, n_injury_events, n_offseason_surgery_near_camp
      - days_missed_*, games_missed_*, activation_found_rate

    target_season_end_year: e.g. 2023 for 2023-24; only events from that year's
      off-season/pre-season (Jun 1 – Oct 19) are used. Injuries older than one
      season are excluded.
    processed_dir: if provided, adds PLAYER_ID via game_level_dataset_*.csv mapping.
    """
    facts = load_injury_facts(csv_path)
    facts = filter_for_preseason_prediction(facts, target_season_end_year)
    facts = add_rule_probabilities_to_facts(facts, target_season_end_year)

    # Exclude Level 0 events (prior in-season severe, no procedure, returned – no carryover)
    # Players whose only qualifying injuries are Level 0 won't appear in the output.
    facts = facts[facts["risk_level"] > 0].copy()

    if processed_dir is not None:
        mapping = build_player_id_mapping(processed_dir)
        facts = add_player_ids_to_facts(facts, mapping)

    facts["_offseason_surgery_near_camp"] = (
        facts["off_season"] & facts["near_training_camp"] & facts["has_surgery"]
    ).astype(int)

    facts = facts.dropna(subset=["PLAYER_ID"]).copy()
    facts["PLAYER_ID"] = pd.to_numeric(facts["PLAYER_ID"], errors="coerce").astype(int)

    agg_spec = dict(
        injury_production_delta=("production_delta", "mean"),
        injury_minutes_delta=("minutes_delta", "mean"),
        injury_extra_miss=("extra_miss", "mean"),
        max_risk_level=("risk_level", "max"),
        n_injury_events=("date", "count"),
        n_offseason_surgery_near_camp=("_offseason_surgery_near_camp", "sum"),
        days_missed_total=("days_missed", "sum"),
        days_missed_max=("days_missed", "max"),
        games_missed_total=("games_missed", "sum"),
        games_missed_max=("games_missed", "max"),
        activation_found_rate=("activation_found", "mean"),
    )

    agg = facts.groupby("PLAYER_ID", as_index=False).agg(**agg_spec)
    agg["season"] = int(target_season_end_year)

    _dur = ["days_missed_total", "days_missed_max", "games_missed_total", "games_missed_max"]
    agg[_dur] = agg[_dur].fillna(0.0)
    return agg


# ---------------------------------------------------------------------------
# CLI / integration
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    root = Path(__file__).resolve().parents[2]
    default_csv = root / "nba_injuries_2018_2023.csv"
    processed_dir = root / "data" / "processed"
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else default_csv
    target_year = int(sys.argv[2]) if len(sys.argv) > 2 else 2023
    features = build_injury_rule_features(
        csv_path,
        target_season_end_year=target_year,
        processed_dir=processed_dir if processed_dir.exists() else None,
    )
    out_path = root / "data" / "processed" / f"injury_fopc_features_{target_year}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(out_path, index=False)
    print(f"Saved: {out_path}")
    print(f"  (pre-season + prior-season severe/surgery, target {target_year}-{target_year + 1})")
