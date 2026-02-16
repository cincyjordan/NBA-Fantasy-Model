import pandas as pd
from pathlib import Path

# Resolve data paths from project root (works when run as script or module)
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = _PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = _PROJECT_ROOT / "data" / "processed"
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)


def load_all_game_logs():
    """
    Load every season of player game logs from data/raw
    """
    all_logs = []

    for file in RAW_DATA_DIR.glob("player_game_logs_*.csv"):
        print(f"Loading {file.name}")
        df = pd.read_csv(file)
        all_logs.append(df)

    if len(all_logs) == 0:
        raise FileNotFoundError(
            "No player_game_logs files found inside data/raw.\n"
            "Make sure your game logs are named like: player_game_logs_2021.csv"
        )

    return pd.concat(all_logs, ignore_index=True)


def build_player_master(logs_df):
    """
    Build unique list of NBA players using PLAYER_ID
    """
    players = logs_df[["PLAYER_ID", "PLAYER_NAME"]].drop_duplicates()

    # Sort for consistency
    players = players.sort_values("PLAYER_NAME").reset_index(drop=True)

    return players


def main():
    print("Building player master table...")

    logs = load_all_game_logs()
    players = build_player_master(logs)

    output_path = PROCESSED_DATA_DIR / "players.csv"
    players.to_csv(output_path, index=False)

    print(f"\nSaved players.csv to: {output_path}")
    print(f"Total active players found: {len(players)}")


if __name__ == "__main__":
    main()
