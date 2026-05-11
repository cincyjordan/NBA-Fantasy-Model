# src/collect/get_game_logs.py

"""
Pull per-player NBA Stats game logs (Regular Season).

TLS: CERTIFICATE_VERIFY_FAILED (common on some Windows/Python installs or behind HTTPS
inspection) is handled by probing stats.nba.com once and automatically switching to the
same mode as ``--ssl-insecure`` if verification fails.

You can also opt in explicitly:

  python src/collect/get_game_logs.py --ssl-insecure
  # PowerShell: $env:NBA_STATS_INSECURE_SSL = "1"; python src/collect/get_game_logs.py

Long-term, fix the OS trust store or install your network's TLS inspection root CA.
"""

from __future__ import annotations

import argparse
import os
import ssl
import sys
import time
from pathlib import Path

import pandas as pd
import requests
from nba_api.stats.endpoints import playergamelog
from nba_api.stats.static import players

# ---------------------------
# CONFIG
# ---------------------------
SEASON = "2023-24"        # NBA Stats season label (not the output filename suffix)
SLEEP_TIME = 0.7          # Seconds between API calls
MAX_RETRIES = 3           # Retries on timeout/failure

# ---------------------------
# PATHS
# ---------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"

RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = RAW_DATA_DIR / "player_game_logs_2024.csv"


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def configure_nba_stats_http(*, insecure: bool) -> None:
    """Point nba_api at a requests.Session with explicit TLS verification policy."""
    from nba_api.stats.library.http import NBAStatsHTTP

    if insecure:
        # Some environments still validate via the process-wide default context; match requests behavior.
        ssl._create_default_https_context = ssl._create_unverified_context  # type: ignore[attr-defined]
        try:
            import urllib3

            urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        except Exception:
            pass
        print(
            "WARNING: TLS certificate verification disabled (--ssl-insecure or NBA_STATS_INSECURE_SSL=1).\n"
            "         Use only when you trust the network path to stats.nba.com.",
            file=sys.stderr,
        )

    sess = requests.Session()
    sess.verify = False if insecure else True
    if not insecure:
        try:
            import certifi

            sess.verify = certifi.where()
        except Exception:
            sess.verify = True

    NBAStatsHTTP.set_session(sess)


def stats_nba_tls_ok() -> bool:
    """Return False only when TLS fails (e.g. certificate verify); True for timeouts or HTTP errors."""
    from nba_api.stats.library.http import NBAStatsHTTP

    sess = NBAStatsHTTP.get_session()
    try:
        sess.head(
            "https://stats.nba.com/",
            timeout=20,
            headers=dict(NBAStatsHTTP.headers),
        )
        return True
    except requests.exceptions.SSLError:
        return False
    except Exception as exc:
        print(f"TLS probe: non-SSL error (continuing): {exc}", file=sys.stderr)
        return True


def ensure_stats_nba_tls(*, insecure_requested: bool) -> None:
    """
    If verification fails, automatically fall back to insecure mode (common on Windows).
    User can still force insecure up front with --ssl-insecure / NBA_STATS_INSECURE_SSL=1.
    """
    configure_nba_stats_http(insecure=insecure_requested)
    if insecure_requested:
        return
    if stats_nba_tls_ok():
        return
    print(
        "stats.nba.com: certificate verification failed; switching to unverified TLS "
        "(same as --ssl-insecure). To skip this message, pass --ssl-insecure explicitly.",
        file=sys.stderr,
    )
    configure_nba_stats_http(insecure=True)
    if not stats_nba_tls_ok():
        raise SystemExit(
            "Still cannot complete a TLS handshake to stats.nba.com. "
            "Check VPN/firewall/proxy, or try another network."
        )


# ---------------------------
# FUNCTIONS
# ---------------------------
def get_active_players_df():
    """Return a dataframe of active NBA players."""
    nba_players = players.get_active_players()
    return pd.DataFrame(nba_players)

def get_player_games(player_id):
    """Fetch game logs for one player with retry logic."""
    for attempt in range(MAX_RETRIES):
        try:
            gamelog = playergamelog.PlayerGameLog(player_id=player_id, season=SEASON)
            df = gamelog.get_data_frames()[0]
            return df
        except Exception as e:
            print(f"Attempt {attempt + 1} failed for player {player_id}: {e}")
            time.sleep(2)  # wait a bit before retry
    print(f"Skipping player {player_id} after {MAX_RETRIES} failed attempts.")
    return pd.DataFrame()

# ---------------------------
# MAIN SCRIPT
# ---------------------------
def main():
    print("Saving to:", OUTPUT_PATH)
    players_df = get_active_players_df()
    print(f"Found {len(players_df)} active players.")

    # Check if output CSV exists already
    if OUTPUT_PATH.exists():
        all_games = [pd.read_csv(OUTPUT_PATH)]
        processed_players = all_games[0]["PLAYER_ID"].unique().tolist()
        print(f"Resuming. Already processed {len(processed_players)} players.")
    else:
        all_games = []
        processed_players = []

    for idx, row in players_df.iterrows():
        player_id = row["id"]
        player_name = row["full_name"]

        if player_id in processed_players:
            print(f"Skipping already processed player: {player_name}")
            continue

        print(f"Pulling: {player_name}")
        df = get_player_games(player_id)

        if not df.empty:
            df["PLAYER_NAME"] = player_name
            df["PLAYER_ID"] = player_id

            # Append to CSV immediately
            if OUTPUT_PATH.exists():
                df.to_csv(OUTPUT_PATH, mode="a", header=False, index=False)
            else:
                df.to_csv(OUTPUT_PATH, index=False)

            all_games.append(df)

        time.sleep(SLEEP_TIME)

    print(f"Finished pulling data. Saved to {OUTPUT_PATH}")

# ---------------------------
# ENTRY POINT
# ---------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Download NBA Stats player game logs to data/raw")
    ap.add_argument(
        "--ssl-insecure",
        action="store_true",
        help="Disable TLS certificate verification (fixes some Windows/ssl errors at your own risk)",
    )
    cli = ap.parse_args()
    insecure_requested = cli.ssl_insecure or _env_truthy("NBA_STATS_INSECURE_SSL")
    ensure_stats_nba_tls(insecure_requested=insecure_requested)
    main()
