import pandas as pd
from datetime import datetime

def map_player_ids(rotowire_df, game_level_df):
    """
    Map player names in Rotowire to PLAYER_IDs from game-level dataset.
    """
    player_mapping = game_level_df[["PLAYER_ID", "PLAYER_NAME"]].drop_duplicates()
    merged = rotowire_df.merge(player_mapping, left_on="player_name", right_on="PLAYER_NAME", how="left")
    return merged

def aggregate_rotowire_features(rotowire_df):
    """
    Aggregate Rotowire injury reports into season-level features per player.
    """
    # Total severity score per player per season
    agg = rotowire_df.groupby(["PLAYER_ID", "season"]).agg(
        total_severity_score=("severity_score", "sum"),
        num_injuries=("severity_score", "count"),
        num_surgeries=("injury_type", lambda x: (x=="surgery").sum()),
        num_recent_injuries=("report_date", lambda x: (pd.to_datetime("today") - pd.to_datetime(x)).dt.days.le(30).sum())
    ).reset_index()

    return agg

def process_nbainjuries(nbainjuries_df, game_level_df):
    """
    Map NBA injuries to PLAYER_IDs and create current injury features.
    """
    # Map player names to PLAYER_IDs
    player_mapping = game_level_df[["PLAYER_ID", "PLAYER_NAME"]].drop_duplicates()
    merged = nbainjuries_df.merge(player_mapping, left_on="player", right_on="PLAYER_NAME", how="left")

    # Create flags
    merged["is_injured"] = merged["status"].apply(lambda x: 1 if x.lower() not in ["healthy", "active"] else 0)
    merged["expected_return_days"] = pd.to_datetime(merged["expected_return"], errors="coerce") - pd.to_datetime("today")
    merged["expected_return_days"] = merged["expected_return_days"].dt.days.fillna(-1)

    injury_features = merged[["PLAYER_ID", "is_injured", "expected_return_days"]]

    return injury_features

def build_injury_features(rotowire_csv, nbainjuries_csv, game_level_csv, output_csv):
    """
    Main function to build per-player injury features CSV.
    """
    # Load datasets
    rotowire_df = pd.read_csv(rotowire_csv)
    nbainjuries_df = pd.read_csv(nbainjuries_csv)
    game_level_df = pd.read_csv(game_level_csv)

    # Map PLAYER_IDs
    rotowire_df = map_player_ids(rotowire_df, game_level_df)

    # Aggregate Rotowire features
    rotowire_features = aggregate_rotowire_features(rotowire_df)

    # Process nbainjuries features
    nbainjuries_features = process_nbainjuries(nbainjuries_df, game_level_df)

    # Merge both features
    merged_features = rotowire_features.merge(nbainjuries_features, on="PLAYER_ID", how="left")

    # Fill missing values
    merged_features.fillna(0, inplace=True)

    # Save output
    merged_features.to_csv(output_csv, index=False)
    print(f"Saved injury features to {output_csv}")


if __name__ == "__main__":
    build_injury_features(
        rotowire_csv="data/processed/rotowire_by_season.csv",
        nbainjuries_csv="data/raw/current_injury_status.csv",
        game_level_csv="data/processed/game_level_dataset_2023.csv",
        output_csv="data/processed/player_injury_features_2023.csv"
    )
