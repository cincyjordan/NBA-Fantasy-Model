"""
Build player directory from raw game logs and enrich with birth dates from NBA Stats API.

Outputs:
  - data/processed/players.csv — PLAYER_ID, PLAYER_NAME (unchanged shape for older scripts)
  - data/processed/player_master.csv — PLAYER_ID, PLAYER_NAME, BIRTHDATE (for age_fopc_rules)

Run from repo root:
  python src/collect/build_player_master.py
  python src/collect/build_player_master.py --no-birthdates   # skip API (fast)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

# Resolve data paths from project root (works when run as script or module)
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = _PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = _PROJECT_ROOT / "data" / "processed"
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

# Be polite to stats.nba.com (no official limit; small delay avoids bursts).
API_DELAY_SEC = 0.4


def load_all_game_logs() -> pd.DataFrame:
    """Load every season of player game logs from data/raw."""
    all_logs: list[pd.DataFrame] = []

    for file in sorted(RAW_DATA_DIR.glob("player_game_logs_*.csv")):
        print(f"Loading {file.name}")
        df = pd.read_csv(file)
        all_logs.append(df)

    if len(all_logs) == 0:
        raise FileNotFoundError(
            "No player_game_logs files found inside data/raw.\n"
            "Make sure your game logs are named like: player_game_logs_2021.csv"
        )

    return pd.concat(all_logs, ignore_index=True)


def build_player_master(logs_df: pd.DataFrame) -> pd.DataFrame:
    """Unique PLAYER_ID / PLAYER_NAME from logs."""
    players = logs_df[["PLAYER_ID", "PLAYER_NAME"]].drop_duplicates()
    players["PLAYER_ID"] = pd.to_numeric(players["PLAYER_ID"], errors="coerce").astype("Int64")
    players = players.dropna(subset=["PLAYER_ID"])
    players["PLAYER_ID"] = players["PLAYER_ID"].astype(int)
    return players.sort_values("PLAYER_NAME").reset_index(drop=True)


def fetch_birthdates_from_nba(player_ids: list[int], *, delay_sec: float = API_DELAY_SEC) -> pd.DataFrame:
    """
    One CommonPlayerInfo call per PLAYER_ID. Returns columns PLAYER_ID, BIRTHDATE (datetime).
    """
    try:
        from nba_api.stats.endpoints import commonplayerinfo  # type: ignore[import-untyped]
    except ImportError as exc:
        raise ImportError("Install nba_api (see requirements.txt).") from exc

    rows: list[dict[str, object]] = []
    pids = sorted({int(p) for p in player_ids if pd.notna(p)})
    n = len(pids)
    ok = 0
    for i, pid in enumerate(pids, start=1):
        if i > 1:
            time.sleep(delay_sec)
        try:
            info = commonplayerinfo.CommonPlayerInfo(player_id=str(pid))
            cdf = info.common_player_info.get_data_frame()
            if cdf is None or cdf.empty:
                rows.append({"PLAYER_ID": pid, "BIRTHDATE": pd.NaT})
                continue
            r0 = cdf.iloc[0]
            api_id = int(pd.to_numeric(r0.get("PERSON_ID"), errors="coerce") or pid)
            raw_birth = r0.get("BIRTHDATE")
            birth = pd.to_datetime(raw_birth, errors="coerce")
            rows.append({"PLAYER_ID": api_id, "BIRTHDATE": birth})
            if pd.notna(birth):
                ok += 1
        except Exception:
            rows.append({"PLAYER_ID": pid, "BIRTHDATE": pd.NaT})
        if i % 25 == 0 or i == n:
            print(f"  birthdates: {i}/{n} requests ({ok} parsed OK so far)")

    out = pd.DataFrame(rows)
    out = out.drop_duplicates(subset=["PLAYER_ID"], keep="last")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build players.csv and player_master.csv from game logs.")
    parser.add_argument(
        "--no-birthdates",
        action="store_true",
        help="Skip NBA API; only write players.csv (no player_master.csv with BIRTHDATE).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=API_DELAY_SEC,
        help=f"Seconds between NBA API calls (default {API_DELAY_SEC}).",
    )
    args = parser.parse_args()

    print("Building player master table...")
    logs = load_all_game_logs()
    players = build_player_master(logs)

    players_path = PROCESSED_DATA_DIR / "players.csv"
    players.to_csv(players_path, index=False)
    print(f"\nSaved players.csv to: {players_path}")
    print(f"Total unique players: {len(players)}")

    if args.no_birthdates:
        print("--no-birthdates: skipping NBA CommonPlayerInfo; not writing player_master.csv")
        return

    print("\nFetching BIRTHDATE from NBA Stats (CommonPlayerInfo)...")
    demo = fetch_birthdates_from_nba(players["PLAYER_ID"].tolist(), delay_sec=args.delay)
    master = players.merge(demo, on="PLAYER_ID", how="left")
    master_path = PROCESSED_DATA_DIR / "player_master.csv"
    master.to_csv(master_path, index=False)
    n_birth = master["BIRTHDATE"].notna().sum()
    print(f"\nSaved player_master.csv to: {master_path}")
    print(f"Rows with BIRTHDATE: {int(n_birth)} / {len(master)}")
    if n_birth < len(master) * 0.9:
        print(
            "[INFO] Some players have missing BIRTHDATE (API errors, retired IDs, or parse issues). "
            "age_fopc_rules will skip those players.",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
