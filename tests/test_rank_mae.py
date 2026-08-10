"""FR-12(c): the rank-MAE scorer reproduces a known value from a fixture.

Every number in the paper is produced by score_ranks, so the cohort filtering
and the rounding it applies are pinned here.
"""

import pandas as pd
import pytest

from nbafantasy.evaluation.rank_mae import rank_from_total, score_ranks, total_fantasy

COMMON = {"Alpha Player", "Beta Player", "Gamma Player"}
ACTUAL = {"Alpha Player": 1, "Beta Player": 2, "Gamma Player": 3}


def test_known_mae():
    preds = pd.DataFrame(
        {"PLAYER_NAME": ["Alpha Player", "Beta Player", "Gamma Player"], "rank": [1, 3, 6]}
    )
    # |1-1| + |3-2| + |6-3| = 4 over 3 players
    mae, n = score_ranks(preds, "rank", COMMON, ACTUAL)

    assert (mae, n) == (round(4 / 3, 2), 3)


def test_players_outside_the_common_set_are_excluded():
    preds = pd.DataFrame(
        {
            "PLAYER_NAME": ["Alpha Player", "Beta Player", "Gamma Player", "Delta Player"],
            "rank": [1, 3, 6, 200],
        }
    )
    mae, n = score_ranks(preds, "rank", COMMON, ACTUAL)

    assert (mae, n) == (round(4 / 3, 2), 3)  # Delta's huge error must not land in the mean


def test_common_players_without_an_actual_rank_are_dropped():
    actual = {"Alpha Player": 1, "Beta Player": 2}  # Gamma has no truth
    preds = pd.DataFrame(
        {"PLAYER_NAME": ["Alpha Player", "Beta Player", "Gamma Player"], "rank": [1, 3, 6]}
    )
    mae, n = score_ranks(preds, "rank", COMMON, actual)

    assert (mae, n) == (0.5, 2)


def test_whitespace_in_names_is_tolerated():
    preds = pd.DataFrame(
        {"PLAYER_NAME": ["  Alpha Player ", "Beta Player", "Gamma Player"], "rank": [1, 3, 6]}
    )
    mae, n = score_ranks(preds, "rank", COMMON, ACTUAL)

    assert (mae, n) == (round(4 / 3, 2), 3)


def test_rank_from_components_is_descending_by_projected_total():
    df = pd.DataFrame(
        {
            "pred_games_played": [70.0, 60.0, 50.0],
            "pred_minutes_per_game": [30.0, 30.0, 30.0],
            "pred_fantasy_pts_per_minute": [1.0, 1.0, 1.0],
        }
    )
    totals = total_fantasy(df)

    assert totals.tolist() == pytest.approx([2100.0, 1800.0, 1500.0])
    assert rank_from_total(totals).tolist() == [1, 2, 3]


def test_ties_share_the_better_rank():
    totals = pd.Series([2100.0, 2100.0, 1500.0])

    assert rank_from_total(totals).tolist() == [1, 1, 3]
