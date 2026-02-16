"""
First-order predicate calculus (FOPC) rules for injury impact on production, minutes, and missed games.

Predicates and rules are implemented so an ML model can use their outputs as features or
soft constraints. All rules produce probabilities (or multiplicative factors) in [0, 1] or [0, ∞).

Notation (FOPC-style):
  - PlacedOnIL(player, date, team, notes): player was placed on IL on date with notes.
  - OffSeason(date): date falls in off-season (Jun–Sep).
  - InSeason(date): date falls in-season (Oct–May).
  - NearTrainingCamp(date): date is late summer / training camp (Aug 15 – Oct 15).
  - Surgery(notes): notes indicate a procedure/surgery.
  - Severe(notes): notes indicate season-ending or high-severity (e.g. out for season, ACL, Achilles).
  - Returned(player, after_date): player was later activated from IL after after_date.

Rules (implications → probability adjustments):
  R1. Off-season surgery near training camp → high risk of production drop, minutes cut, additional misses.
  R2. Off-season surgery not near camp → moderate risk.
  R3. In-season severe injury then return → moderate risk for some period.
  R4. In-season non-severe (returned) → lower but non-zero risk.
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

    # Did this player later get activated? (same player, team; any activation date > this placement date)
    activations = df[df["Notes"].fillna("").str.contains("activated from IL", case=False, na=False)].copy()
    activations["player"] = activations["Acquired"].map(_normalize_player_name)
    activations["act_date"] = pd.to_datetime(activations["Date"])
    activations = activations.rename(columns={"Team": "team"})[["player", "team", "act_date"]]
    placed["_idx"] = np.arange(len(placed))
    merged = placed.merge(activations, on=["player", "team"], how="left")
    merged["returned"] = merged["act_date"] > merged["date"]
    returned_by_idx = merged.groupby("_idx")["returned"].any()
    placed["returned"] = placed["_idx"].map(returned_by_idx).fillna(False).astype(bool)
    placed = placed.drop(columns=["_idx"], errors="ignore")

    return placed[["player", "team", "date", "notes", "off_season", "in_season", "near_training_camp", "has_surgery", "severe", "returned"]]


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

def rule_probabilities(row: pd.Series) -> tuple[float, float, float]:
    """
    Apply FOPC rules to one injury fact; return (P_production_drop, P_minutes_cut, P_extra_miss).

    Rule semantics:
      R1: OffSeason ∧ NearTrainingCamp ∧ Surgery → high risk (all three).
      R2: OffSeason ∧ Surgery ∧ ¬NearTrainingCamp → moderate risk.
      R3: InSeason ∧ Severe ∧ Returned → moderate risk (post-return period).
      R4: InSeason ∧ ¬Severe ∧ Returned → low risk.
      R5: InSeason ∧ Severe ∧ ¬Returned → high risk (still out).
    """
    off = row.get("off_season", False)
    inc = row.get("in_season", False)
    near_camp = row.get("near_training_camp", False)
    surgery = row.get("has_surgery", False)
    severe = row.get("severe", False)
    returned = row.get("returned", False)

    # Default: no adjustment
    p_prod, p_min, p_miss = 0.0, 0.0, 0.0

    if off and near_camp and surgery:
        # R1: Off-season surgery near camp
        p_prod, p_min, p_miss = 0.75, 0.80, 0.70
    elif off and surgery and not near_camp:
        # R2: Off-season surgery, not near camp
        p_prod, p_min, p_miss = 0.50, 0.55, 0.45
    elif off and not surgery and near_camp:
        # Off-season injury (no surgery) near camp
        p_prod, p_min, p_miss = 0.45, 0.50, 0.50
    elif inc and severe and returned:
        # R3: In-season severe, later returned
        p_prod, p_min, p_miss = 0.55, 0.60, 0.55
    elif inc and severe and not returned:
        # R5: In-season severe, not yet returned (or out for season)
        p_prod, p_min, p_miss = 0.90, 0.95, 0.95
    elif inc and not severe and returned:
        # R4: In-season mild, returned
        p_prod, p_min, p_miss = 0.25, 0.30, 0.35
    elif inc and not severe and not returned:
        # In-season mild, not returned (recent or DTD)
        p_prod, p_min, p_miss = 0.40, 0.45, 0.60

    return (float(p_prod), float(p_min), float(p_miss))


def add_rule_probabilities_to_facts(facts_df: pd.DataFrame) -> pd.DataFrame:
    """Add columns P_production_drop, P_minutes_cut, P_extra_miss to the facts dataframe."""
    probs = facts_df.apply(rule_probabilities, axis=1)
    facts_df = facts_df.copy()
    facts_df["P_production_drop"] = [p[0] for p in probs]
    facts_df["P_minutes_cut"] = [p[1] for p in probs]
    facts_df["P_extra_miss"] = [p[2] for p in probs]
    return facts_df


# ---------------------------------------------------------------------------
# Aggregate per player (or player-season) for ML features
# ---------------------------------------------------------------------------

def build_injury_rule_features(
    csv_path: str | Path,
    as_of_date: datetime | str | None = None,
    group_by_player_only: bool = True,
) -> pd.DataFrame:
    """
    Load injury CSV, apply FOPC rules, and aggregate per player (or player-season).

    Returns a dataframe with one row per player (or per player-season) and columns:
      - player (and optionally season)
      - max_P_production_drop, max_P_minutes_cut, max_P_extra_miss (worst case in window)
      - mean_P_* (average over events)
      - n_injury_events, n_offseason_surgery_near_camp, n_inseason_severe_returned, etc.

    as_of_date: only consider events on or before this date (for backtesting).
    """
    facts = load_injury_facts(csv_path)
    facts = add_rule_probabilities_to_facts(facts)

    if as_of_date is not None:
        d = pd.to_datetime(as_of_date)
        facts = facts[facts["date"] <= d]

    facts["season"] = facts["date"].dt.year + (facts["date"].dt.month >= 10).astype(int)

    facts["_offseason_surgery_near_camp"] = (
        facts["off_season"] & facts["near_training_camp"] & facts["has_surgery"]
    ).astype(int)

    if group_by_player_only:
        agg = facts.groupby("player").agg(
            max_P_production_drop=("P_production_drop", "max"),
            max_P_minutes_cut=("P_minutes_cut", "max"),
            max_P_extra_miss=("P_extra_miss", "max"),
            mean_P_production_drop=("P_production_drop", "mean"),
            mean_P_minutes_cut=("P_minutes_cut", "mean"),
            mean_P_extra_miss=("P_extra_miss", "mean"),
            n_injury_events=("date", "count"),
            n_offseason_surgery_near_camp=("_offseason_surgery_near_camp", "sum"),
        ).reset_index()
        return agg

    # Per player-season
    agg = facts.groupby(["player", "season"]).agg(
        max_P_production_drop=("P_production_drop", "max"),
        max_P_minutes_cut=("P_minutes_cut", "max"),
        max_P_extra_miss=("P_extra_miss", "max"),
        mean_P_production_drop=("P_production_drop", "mean"),
        mean_P_minutes_cut=("P_minutes_cut", "mean"),
        mean_P_extra_miss=("P_extra_miss", "mean"),
        n_injury_events=("date", "count"),
        n_offseason_surgery_near_camp=("_offseason_surgery_near_camp", "sum"),
    ).reset_index()
    return agg


# ---------------------------------------------------------------------------
# CLI / integration
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    default_csv = Path(__file__).resolve().parents[2] / "nba_injuries_2018_2023.csv"
    csv_path = sys.argv[1] if len(sys.argv) > 1 else default_csv
    facts = load_injury_facts(csv_path)
    facts = add_rule_probabilities_to_facts(facts)
    features = build_injury_rule_features(csv_path, group_by_player_only=True)
    out_dir = Path(csv_path).parent
    facts_out = out_dir / "injury_facts_with_fopc_probabilities.csv"
    features_out = out_dir / "injury_fopc_features_by_player.csv"
    facts.to_csv(facts_out, index=False)
    features.to_csv(features_out, index=False)
    print("FOPC rule outputs saved to:")
    print(f"  {facts_out}")
    print(f"  {features_out}")
