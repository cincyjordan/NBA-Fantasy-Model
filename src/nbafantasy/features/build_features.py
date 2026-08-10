import pandas as pd

def preprocess_dates(df):
    # let pandas infer mixed formats
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"], format="mixed", errors="coerce")

    # check for failed parses
    bad_dates = df["GAME_DATE"].isna().sum()
    if bad_dates > 0:
        print(f"WARNING: {bad_dates} rows had invalid dates and were dropped")
        df = df.dropna(subset=["GAME_DATE"])

    # sort chronologically per player
    df = df.sort_values(["PLAYER_ID", "GAME_DATE"])

    # reset index
    df = df.reset_index(drop=True)

    return df


def add_fantasy_points(df):
    from nbafantasy.features.calc_fantasy_points import calc_fantasy_points
    df["fantasy_points"] = df.apply(calc_fantasy_points, axis=1)
    df["FPPM"] = df["fantasy_points"] / df["MIN"].replace(0, 1)  # avoid divide by 0
    return df

def add_rest_features(df):
    df = df.sort_values(["PLAYER_ID", "GAME_DATE"])
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])

    # days since last game
    df["days_since_last_game"] = (
        df.groupby("PLAYER_ID")["GAME_DATE"]
        .diff()
        .dt.days
    )

    # back-to-back
    df["back_to_back"] = (df["days_since_last_game"] == 1).astype(int)

    # games played in last 7 days (NO LEAKAGE)
    df["games_last_7"] = 0

    for player_id, group in df.groupby("PLAYER_ID"):
        dates = group["GAME_DATE"]
        counts = []

        for i in range(len(dates)):
            current_date = dates.iloc[i]
            past_games = dates[(dates < current_date) & (dates >= current_date - pd.Timedelta(days=7))]
            counts.append(len(past_games))

        df.loc[group.index, "games_last_7"] = counts

    return df



def add_rolling_stats(df):
    df = df.sort_values(["PLAYER_ID", "GAME_DATE"])

    df["rolling_5_FPPM"] = (
        df.groupby("PLAYER_ID")["FPPM"]
        .shift(1)
        .rolling(5, min_periods=1)
        .mean()
    )

    df["rolling_5_MIN"] = (
        df.groupby("PLAYER_ID")["MIN"]
        .shift(1)
        .rolling(5, min_periods=1)
        .mean()
    )

    return df
