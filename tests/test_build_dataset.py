"""FR-12(a): the modeling dataset builds correctly from checked-in fixture CSVs.

The fixtures are 3 players x 3 seasons (2019/2020/2021) with hand-written FOPC
exports, so the expected shape and the merged FOPC values are known by
construction rather than copied from a previous run.
"""

import pandas as pd

from nbafantasy.modeling.build_dataset import (
    AUDIT_PRIOR_COLS,
    FEATURE_COLS,
    FOPC_FEATURE_COLS,
    LAG_COLS,
    RECONSTRUCTION_COLS,
    TARGET_COLS,
    build_training_data,
)

# 3 seasons means 2 usable target seasons (the earliest has no prior), 3 players each.
EXPECTED_ROWS = 6


def test_row_count_and_columns(fixture_processed_dir):
    df = build_training_data(fixture_processed_dir)

    assert len(df) == EXPECTED_ROWS
    expected_cols = (
        ["PLAYER_ID", "PLAYER_NAME", "target_season"]
        + LAG_COLS
        + AUDIT_PRIOR_COLS
        + RECONSTRUCTION_COLS
        + FOPC_FEATURE_COLS
        + TARGET_COLS
    )
    assert list(df.columns) == expected_cols
    assert sorted(df["target_season"].unique().tolist()) == ["2020", "2021"]


def test_no_feature_is_null_and_targets_come_from_the_target_season(fixture_processed_dir):
    df = build_training_data(fixture_processed_dir)

    # FOPC columns are always filled (0.0 when the source row is absent).
    assert df[FOPC_FEATURE_COLS].notna().all().all()
    # gp_prior_blended is the residual-reconstruction column; rows without it are dropped.
    assert df["gp_prior_blended"].notna().all()
    assert "gp_prior_blended" not in FEATURE_COLS  # must never be a model input

    alpha_2021 = df[(df["PLAYER_ID"] == 101) & (df["target_season"] == "2021")].iloc[0]
    assert alpha_2021["games_played"] == 68           # 2021 season row
    assert alpha_2021["gp_lag1"] == 72                # 2020
    assert alpha_2021["gp_lag2"] == 70                # 2019
    assert pd.isna(alpha_2021["gp_lag3"])             # no 2018 fixture


def test_lag_and_prior_arithmetic(fixture_processed_dir):
    df = build_training_data(fixture_processed_dir)
    row = df[(df["PLAYER_ID"] == 102) & (df["target_season"] == "2021")].iloc[0]

    assert row["gp_lag1"] == 58 and row["gp_lag2"] == 60
    assert row["gp_trend"] == 58 - 60

    # Blended prior renormalizes the 0.50/0.35/0.15 weights over available lags.
    expected_prior = (0.50 * 58 + 0.35 * 60) / (0.50 + 0.35)
    assert row["gp_prior_blended"] == expected_prior


def test_fopc_blocks_merge_from_the_right_season_files(fixture_processed_dir):
    """Injury FOPC lags one year behind the target; age and role are same-year."""
    df = build_training_data(fixture_processed_dir)

    # Target 2020 reads injury_fopc_features_2019, where player 101 carries the deltas.
    alpha_2020 = df[(df["PLAYER_ID"] == 101) & (df["target_season"] == "2020")].iloc[0]
    assert alpha_2020["injury_production_delta"] == -0.02
    assert alpha_2020["injury_extra_miss"] == 0.05
    assert alpha_2020["age_production_delta"] == -0.01   # age_fopc_features_2020
    assert alpha_2020["rotation_certainty"] == 1.00      # target_option_rank 1

    # Target 2021 reads injury_fopc_features_2020, where player 102 carries them.
    beta_2021 = df[(df["PLAYER_ID"] == 102) & (df["target_season"] == "2021")].iloc[0]
    assert beta_2021["injury_minutes_delta"] == -0.06
    assert beta_2021["games_missed_total"] == 11
    assert beta_2021["rotation_certainty"] == 0.85       # target_option_rank 4

    # Player 103 has no injury rows in either file: filled with 0, not NaN.
    gamma_2021 = df[(df["PLAYER_ID"] == 103) & (df["target_season"] == "2021")].iloc[0]
    assert gamma_2021["injury_production_delta"] == 0.0
    assert gamma_2021["rotation_certainty"] == 0.40      # target_option_rank 8
