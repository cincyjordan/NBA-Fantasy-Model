"""
Offseason enrichment for player_movement_season_bridge.csv.

Adds transaction-style labels (heuristic), usage redistribution heuristics, and
role/minutes context.

Minutes and usage are primary drivers of fantasy output; they are modeled as dependent
on roster context (departing vs incoming talent, depth proxies). This is heuristic
structured logic, not ML.

All functions degrade gracefully when optional columns (role_label, etc.) are missing.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

PROCESSED_DEFAULT = Path(__file__).resolve().parents[2] / "data" / "processed"


def _norm_team(x) -> str:
    if pd.isna(x):
        return ""
    return str(x).strip().upper()


def build_offseason_transaction_features(
    bridge: pd.DataFrame,
    *,
    processed_dir: Path | None = None,
    latest_season: str,
    target_season: str,
    previous_roster_full: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Heuristic transaction-oriented features mergeable onto the season bridge (by PLAYER_ID).

    ``transaction_movement_type`` uses {none, free_agent, unknown, cut, waiver} (no NBA
    transaction log — team deltas plus optional roster history / prior minutes).

    Does not use official transaction feeds; infers from prior vs target opening rosters plus
    optional history in roster_roles_players_*.csv.
    """
    processed_dir = processed_dir or PROCESSED_DEFAULT
    prev_s = int(str(latest_season).strip())
    tgt_s = int(str(target_season).strip())
    out = bridge[["PLAYER_ID"]].copy()

    col_prev = f"team_season_{prev_s}"
    col_tgt = f"team_season_{tgt_s}"
    if col_prev not in bridge.columns or col_tgt not in bridge.columns:
        return _empty_transaction_frame(out)

    mt = bridge.get("movement_type", pd.Series([pd.NA] * len(bridge)))

    min_by_pid: dict[int, float] = {}
    usage_by_pid_tx: dict[int, float] = {}
    if previous_roster_full is not None and not previous_roster_full.empty:
        prm = previous_roster_full.copy()
        prm["player_id"] = pd.to_numeric(prm["player_id"], errors="coerce")
        prm = prm.dropna(subset=["player_id"])
        if "minutes" in prm.columns:
            prm["minutes"] = pd.to_numeric(prm["minutes"], errors="coerce").fillna(0)
            for pid, g in prm.groupby("player_id"):
                min_by_pid[int(pid)] = float(g["minutes"].max())
        if "usage" in prm.columns:
            prm["usage"] = pd.to_numeric(prm["usage"], errors="coerce")
            idx = prm.groupby("player_id")["minutes"].idxmax()
            for pid, u in zip(
                prm.loc[idx, "player_id"].astype(int),
                prm.loc[idx, "usage"],
            ):
                if pd.notna(u):
                    usage_by_pid_tx[int(pid)] = float(u)

    signed_team = []
    left_team = []
    tx_type = []
    is_new = []
    is_returning = []
    off_change = []
    n_changes = []

    history = _load_roster_history(processed_dir)

    for _, row in bridge.iterrows():
        pid = int(row["PLAYER_ID"])
        pt = row.get(col_prev)
        tt = row.get(col_tgt)
        ptn, ttn = _norm_team(pt), _norm_team(tt)
        m = str(row.get("movement_type", "") or "")

        st = lt = pd.NA
        tx = "unknown"
        new_f = ret_f = 0
        chg = 0
        nch = 0

        if m == "same_team" and ptn and ttn and ptn == ttn:
            tx = "none"
            nch = 0
        elif m == "new_player":
            st = tt
            tx = "free_agent"
            new_f = 1
            ret_f = 1 if _played_for_team_before(pid, ttn, history, before_season=prev_s) else 0
            chg = 1
            nch = max(0, _count_team_changes(pid, history, anchor_season=prev_s))
        elif m == "changed_team":
            st, lt = tt, pt
            u_prev = usage_by_pid_tx.get(pid, np.nan)
            if pd.notna(u_prev) and u_prev >= 22:
                tx = "trade"
            elif pd.notna(u_prev) and u_prev <= 12:
                tx = "free_agent"
            else:
                tx = "unknown"
            new_f = 1
            chg = 1
            nch = max(1, _count_team_changes(pid, history, anchor_season=prev_s))
            ret_f = 1 if _played_for_team_before(pid, ttn, history, before_season=prev_s) else 0
        elif m == "left_league":
            lt = pt
            pm = min_by_pid.get(pid, 9999.0)
            tx = "waiver" if pm < 400 else "cut"
            chg = 1
            nch = 1
        elif m == "unknown":
            tx = "unknown"
            chg = 0
            nch = 0

        signed_team.append(st)
        left_team.append(lt)
        tx_type.append(tx)
        is_new.append(new_f)
        is_returning.append(ret_f)
        off_change.append(chg)
        n_changes.append(nch)

    out["signed_team"] = signed_team
    out["left_team"] = left_team
    out["transaction_movement_type"] = tx_type
    out["is_new_team"] = is_new
    out["is_returning_player"] = is_returning
    out["offseason_team_change"] = off_change
    out["number_of_team_changes"] = n_changes
    return out


def _empty_transaction_frame(base: pd.DataFrame) -> pd.DataFrame:
    z = [pd.NA] * len(base)
    n = len(base)
    base = base.copy()
    base["signed_team"] = z
    base["left_team"] = z
    base["transaction_movement_type"] = ["unknown"] * n
    base["is_new_team"] = [0] * n
    base["is_returning_player"] = [0] * n
    base["offseason_team_change"] = [0] * n
    base["number_of_team_changes"] = [0] * n
    return base


def _load_roster_history(processed_dir: Path) -> pd.DataFrame:
    """Stack roster_roles_players_*.csv with season from filename."""
    frames = []
    for path in sorted(processed_dir.glob("roster_roles_players_*.csv")):
        m = re.search(r"roster_roles_players_(\d{4})\.csv$", path.name)
        if not m:
            continue
        try:
            df = pd.read_csv(path)
            df["season"] = int(m.group(1))
            pid = df.get("PLAYER_ID", df.get("player_id"))
            df["PLAYER_ID"] = pd.to_numeric(pid, errors="coerce")
            df["team"] = df["team"].astype(str).str.upper()
            frames.append(df[["PLAYER_ID", "team", "season"]].dropna(subset=["PLAYER_ID"]))
        except Exception:
            continue
    if not frames:
        return pd.DataFrame(columns=["PLAYER_ID", "team", "season"])
    return pd.concat(frames, ignore_index=True)


def _played_for_team_before(
    player_id: int, team: str, history: pd.DataFrame, before_season: int
) -> bool:
    if not team or history.empty:
        return False
    sub = history[
        (history["PLAYER_ID"] == player_id)
        & (history["team"] == team)
        & (history["season"] < before_season)
    ]
    return len(sub) > 0


def _count_team_changes(player_id: int, history: pd.DataFrame, anchor_season: int) -> int:
    """Distinct teams in roster history up to anchor_season (inclusive)."""
    if history.empty:
        return 0
    sub = history[
        (history["PLAYER_ID"] == player_id) & (history["season"] <= anchor_season)
    ]
    if sub.empty:
        return 0
    return int(sub["team"].nunique())


def estimate_usage_after_roster_change(
    bridge: pd.DataFrame,
    previous_roster_full: pd.DataFrame,
    *,
    latest_season: str,
    target_season: str,
) -> pd.DataFrame:
    """
    Heuristic adjusted usage projection from roster churn (no ML).

    Uses prior-season usage and minutes to weight departing / incoming player buckets per team.
    """
    prev_s = int(str(latest_season).strip())
    col_prev = f"team_season_{prev_s}"
    col_tgt = f"team_season_{int(str(target_season).strip())}"

    out = bridge[["PLAYER_ID"]].copy()
    out["adjusted_usage_projection"] = np.nan

    if previous_roster_full.empty or col_prev not in bridge.columns:
        return out

    pr = previous_roster_full.copy()
    pr["player_id"] = pd.to_numeric(pr["player_id"], errors="coerce")
    pr = pr.dropna(subset=["player_id"])
    pr["player_id"] = pr["player_id"].astype(int)
    pr["team"] = pr["team"].astype(str).str.upper()
    if "usage" not in pr.columns:
        pr["usage"] = np.nan
    if "minutes" not in pr.columns:
        pr["minutes"] = 0.0
    pr["usage"] = pd.to_numeric(pr["usage"], errors="coerce")
    pr["minutes"] = pd.to_numeric(pr["minutes"], errors="coerce").fillna(0)
    pr = pr.sort_values("minutes", ascending=False).drop_duplicates(
        subset=["player_id"], keep="first"
    )

    usage_by_pid = pr.set_index("player_id")["usage"]
    min_by_pid = pr.set_index("player_id")["minutes"]

    prev_by_team: dict[str, set[int]] = {}
    for _, r in pr.iterrows():
        prev_by_team.setdefault(r["team"], set()).add(int(r["player_id"]))

    target_by_team: dict[str, set[int]] = {}
    if col_tgt in bridge.columns:
        for _, r in bridge.iterrows():
            tid = int(r["PLAYER_ID"])
            tt = _norm_team(r.get(col_tgt))
            if tt:
                target_by_team.setdefault(tt, set()).add(tid)

    # Team-level departing / incoming usage (minutes-weighted contributions)
    team_depart: dict[str, float] = {}
    team_join: dict[str, float] = {}
    for team, pids_prev in prev_by_team.items():
        pids_t = target_by_team.get(team, set())
        left = pids_prev - pids_t
        joined = pids_t - pids_prev
        team_depart[team] = sum(
            float(usage_by_pid.get(pid, np.nan) or 0)
            * float(min_by_pid.get(pid, 0) or 0)
            for pid in left
        )
        team_join[team] = sum(
            float(usage_by_pid.get(pid, np.nan) or 0)
            * float(min_by_pid.get(pid, 0) or 0)
            for pid in joined
        )

    team_minutes_sum = pr.groupby("team")["minutes"].sum().to_dict()

    adj = []
    for _, row in bridge.iterrows():
        pid = int(row["PLAYER_ID"])
        pt = _norm_team(row.get(col_prev))
        tt = _norm_team(row.get(col_tgt)) if col_tgt in bridge.columns else ""
        m = str(row.get("movement_type", "") or "")
        u0 = usage_by_pid.get(pid, np.nan)
        base = float(u0) if pd.notna(u0) else np.nan
        if m == "left_league" or np.isnan(base):
            adj.append(np.nan)
            continue
        if m == "unknown":
            adj.append(base)
            continue

        tsum = max(team_minutes_sum.get(pt, 0), 1.0)
        vacated = team_depart.get(pt, 0.0) / tsum if pt else 0.0
        crowded = team_join.get(tt, 0.0) / max(team_minutes_sum.get(tt, 1.0), 1.0) if tt else 0.0

        delta = 0.0
        if m == "same_team" and pt and pt == tt:
            delta = 0.12 * vacated * min(base / 25.0, 1.5)
        elif m == "changed_team" and tt:
            delta = -0.10 * crowded * min(base / 25.0, 1.5)
        elif m == "new_player" and tt:
            delta = -0.08 * crowded * min(base / 25.0, 1.5)
        else:
            adj.append(base)
            continue

        projected = base + delta * 25.0
        projected = float(np.clip(projected, 5.0, 45.0))
        adj.append(projected)

    out["adjusted_usage_projection"] = adj
    return out


def build_role_minutes_context(
    bridge: pd.DataFrame,
    previous_roster_full: pd.DataFrame,
    *,
    latest_season: str,
    target_season: str,
) -> pd.DataFrame:
    """
    role_change_indicator: 1 if team changed vs prior snapshot (role likely unstable), else 0.

    minutes_projection_adjustment: heuristic in approximate minutes per game delta [-6, 6]
    from vacated/joined minutes share on team and prior minutes trend proxy.
    """
    prev_s = int(str(latest_season).strip())
    col_prev = f"team_season_{prev_s}"
    col_tgt = f"team_season_{int(str(target_season).strip())}"

    out = bridge[["PLAYER_ID"]].copy()
    out["role_change_indicator"] = 0
    out["minutes_projection_adjustment"] = 0.0

    if col_prev not in bridge.columns or previous_roster_full.empty:
        return out

    pr = previous_roster_full.copy()
    pr["player_id"] = pd.to_numeric(pr["player_id"], errors="coerce")
    pr = pr.dropna(subset=["player_id"])
    pr["player_id"] = pr["player_id"].astype(int)
    pr["team"] = pr["team"].astype(str).str.upper()
    if "minutes" not in pr.columns:
        pr["minutes"] = 0.0
    if "minutes_per_game" in pr.columns:
        mpg = pd.to_numeric(pr["minutes_per_game"], errors="coerce")
    else:
        gp = pd.to_numeric(pr.get("games_played", pd.Series(1, index=pr.index)), errors="coerce").replace(
            0, np.nan
        )
        mpg = pd.to_numeric(pr["minutes"], errors="coerce") / gp.fillna(1)
    pr["_mpg"] = mpg.fillna(0)
    pr = pr.sort_values("_mpg", ascending=False).drop_duplicates(
        subset=["player_id"], keep="first"
    )

    starter_like = None
    if "role_label" in pr.columns:
        starter_like = pr["role_label"].astype(str).str.contains(
            "Franchise|Primary|Starter|Engine", case=False, regex=True
        )
    elif "minutes_tier" in pr.columns:
        starter_like = pr["minutes_tier"].astype(str).str.contains("Heavy|Starter", case=False)
    if starter_like is None:
        starter_like = pd.Series(False, index=pr.index)
    pr["_starter_like"] = starter_like

    prev_by_team: dict[str, set[int]] = {}
    for _, r in pr.iterrows():
        prev_by_team.setdefault(r["team"], set()).add(int(r["player_id"]))

    target_by_team: dict[str, set[int]] = {}
    if col_tgt in bridge.columns:
        for _, r in bridge.iterrows():
            tt = _norm_team(r.get(col_tgt))
            if tt:
                target_by_team.setdefault(tt, set()).add(int(r["PLAYER_ID"]))

    min_by_pid = pr.set_index("player_id")["minutes"]
    mpg_by_pid = pr.set_index("player_id")["_mpg"]
    start_by_pid = pr.set_index("player_id")["_starter_like"]

    team_mpg_sum = pr.groupby("team")["_mpg"].sum().to_dict()

    rci = []
    mpa = []
    for _, row in bridge.iterrows():
        pid = int(row["PLAYER_ID"])
        pt = _norm_team(row.get(col_prev))
        tt = _norm_team(row.get(col_tgt)) if col_tgt in bridge.columns else ""
        m = str(row.get("movement_type", "") or "")

        rci.append(1 if m in ("changed_team", "new_player") else 0)

        p_mpg = float(mpg_by_pid.get(pid, 0) or 0)
        adj_min = 0.0
        if m == "same_team" and pt and pt == tt:
            pids_prev = prev_by_team.get(pt, set())
            pids_t = target_by_team.get(pt, set())
            left = pids_prev - pids_t
            vac_m = sum(float(min_by_pid.get(x, 0) or 0) for x in left)
            t_m = max(sum(float(min_by_pid.get(x, 0) or 0) for x in pids_prev), 1.0)
            share = vac_m / t_m
            boost = 2.5 * share
            if bool(start_by_pid.get(pid, False)):
                boost *= 1.15
            adj_min = min(6.0, boost)
        elif m in ("changed_team", "new_player") and tt:
            joined = target_by_team.get(tt, set()) - prev_by_team.get(tt, set())
            inc_m = sum(float(min_by_pid.get(x, 0) or 0) for x in joined if x != pid)
            tcap = max(team_mpg_sum.get(tt, 200), 1.0)
            crowd = inc_m / tcap
            adj_min = -min(6.0, 4.0 * crowd)
            if bool(start_by_pid.get(pid, False)):
                adj_min *= 0.85

        mpa.append(float(np.clip(adj_min, -6.0, 6.0)))

    out["role_change_indicator"] = rci
    out["minutes_projection_adjustment"] = mpa
    return out


def enrich_player_movement_bridge(
    bridge: pd.DataFrame,
    previous_roster_full: pd.DataFrame,
    *,
    processed_dir: Path | None = None,
    latest_season: str,
    target_season: str,
) -> pd.DataFrame:
    """Left-merge enrichment blocks onto bridge; drops duplicate PLAYER_ID columns."""
    processed_dir = processed_dir or PROCESSED_DEFAULT
    tx = build_offseason_transaction_features(
        bridge,
        processed_dir=processed_dir,
        latest_season=latest_season,
        target_season=target_season,
        previous_roster_full=previous_roster_full,
    )
    usage = estimate_usage_after_roster_change(
        bridge,
        previous_roster_full,
        latest_season=latest_season,
        target_season=target_season,
    )
    role = build_role_minutes_context(
        bridge,
        previous_roster_full,
        latest_season=latest_season,
        target_season=target_season,
    )

    out = bridge.copy()
    for block in (tx, usage, role):
        add_cols = [c for c in block.columns if c != "PLAYER_ID"]
        sub = block[["PLAYER_ID"] + add_cols]
        out = out.merge(sub, on="PLAYER_ID", how="left")
    return out
