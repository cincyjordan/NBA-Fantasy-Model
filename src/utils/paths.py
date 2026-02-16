from pathlib import Path

# Root project directory (nba_fantasy_model)
BASE_DIR = Path(__file__).resolve().parents[2]

# Data folders
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Automatically create processed folder if it doesn't exist
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
