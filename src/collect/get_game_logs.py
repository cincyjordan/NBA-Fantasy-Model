# src/collect/get_game_logs.py

import os
import time
import pandas as pd
from nba_api.stats.static import players
from nba_api.stats.endpoints import playergamelog

# ---------------------------
# CONFIG
# ---------------------------
SEASON = "2018-19"        # Change to current season if needed
SLEEP_TIME = 0.7          # Seconds between API calls
MAX_RETRIES = 3           # Retries on timeout/failure

# ---------------------------
# PATHS
# ---------------------------
# Project root
PROJECT_ROOT = os.getcwd()  # current terminal directory

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")

# create folders if missing
os.makedirs(RAW_DATA_DIR, exist_ok=True)

OUTPUT_PATH = os.path.join(RAW_DATA_DIR, "player_game_logs_2019.csv")

print("Saving to:", OUTPUT_PATH)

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
    players_df = get_active_players_df()
    print(f"Found {len(players_df)} active players.")

    # Check if output CSV exists already
    if os.path.exists(OUTPUT_PATH):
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
            if os.path.exists(OUTPUT_PATH):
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
    main()
