"""FR-12(b): apply_injury_fopc_to_predictions matches hand-computed values.

This is the function that turns 51.68 into 49.86, so its arithmetic is pinned
explicitly rather than compared against a stored output.

    GP  -> pred_GP  * (1 - clip(injury_extra_miss, 0, 1)),  clipped to [0, 82]
    MPG -> pred_MPG * (1 + injury_minutes_delta),           clipped to >= 0
    FPM -> pred_FPM * (1 + injury_production_delta),        clipped to >= 0
"""

import pandas as pd
import pytest

from nbafantasy.modeling.posthoc import (
    apply_injury_fopc_to_predictions,
    fantasy_total_from_preds,
)


@pytest.fixture
def preds() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "PLAYER_ID": [1, 2, 3, 4],
            "PLAYER_NAME": ["headwind", "clean", "over_cap", "full_miss"],
            "pred_games_played": [70.0, 65.0, 90.0, 80.0],
            "pred_minutes_per_game": [30.0, 28.0, 34.0, 25.0],
            "pred_fantasy_pts_per_minute": [1.0, 0.9, 1.2, 0.8],
            "injury_production_delta": [-0.02, 0.0, 0.0, 0.0],
            "injury_minutes_delta": [-0.05, 0.0, 0.0, 0.0],
            "injury_extra_miss": [0.10, 0.0, 0.0, 1.5],
        }
    )


def test_adjusted_components_are_hand_computable(preds):
    out = apply_injury_fopc_to_predictions(preds)
    row = out.iloc[0]

    assert row["pred_games_played"] == pytest.approx(70.0 * (1 - 0.10))       # 63.0
    assert row["pred_minutes_per_game"] == pytest.approx(30.0 * (1 - 0.05))   # 28.5
    assert row["pred_fantasy_pts_per_minute"] == pytest.approx(1.0 * (1 - 0.02))  # 0.98
    assert row["pred_total_fantasy"] == pytest.approx(63.0 * 28.5 * 0.98)     # 1759.59


def test_zero_fopc_player_is_untouched(preds):
    out = apply_injury_fopc_to_predictions(preds)
    row = out.iloc[1]

    assert row["pred_games_played"] == 65.0
    assert row["pred_minutes_per_game"] == 28.0
    assert row["pred_fantasy_pts_per_minute"] == 0.9
    assert row["injury_posthoc_applied"] == 0


def test_games_played_is_clipped_to_a_season(preds):
    out = apply_injury_fopc_to_predictions(preds)

    assert out.iloc[2]["pred_games_played"] == 82.0   # 90 with no adjustment -> season cap
    assert out.iloc[3]["pred_games_played"] == 0.0    # extra_miss 1.5 clips to 1.0 -> 0 games


def test_raw_predictions_are_preserved_when_requested(preds):
    out = apply_injury_fopc_to_predictions(preds, keep_raw=True)

    assert out.iloc[0]["pred_games_played_before_injury"] == 70.0
    assert out.iloc[0]["pred_minutes_per_game_before_injury"] == 30.0
    assert out.iloc[0]["pred_fantasy_pts_per_minute_before_injury"] == 1.0
    assert list(out["injury_posthoc_applied"]) == [1, 0, 0, 1]


def test_subtractive_gp_mode(preds):
    """gp_miss_scale switches GP from multiplicative to subtractive."""
    out = apply_injury_fopc_to_predictions(preds, gp_miss_scale=20.0)

    assert out.iloc[0]["pred_games_played"] == pytest.approx(70.0 - 0.10 * 20.0)  # 68.0


def test_fantasy_total_helper_multiplies_the_three_components(preds):
    total = fantasy_total_from_preds(preds)

    assert total.iloc[0] == pytest.approx(70.0 * 30.0 * 1.0)


def test_missing_prediction_column_is_an_error(preds):
    with pytest.raises(KeyError, match="pred_games_played"):
        apply_injury_fopc_to_predictions(preds.drop(columns=["pred_games_played"]))
