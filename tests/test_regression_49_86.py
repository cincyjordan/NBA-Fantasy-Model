"""FR-13: the "reorg changed nothing" guarantee, and the pre-flight check for PRD-1.

The paper's headline is rank MAE 49.86 on the 170-player common set: a Random
Forest trained WITHOUT the injury delta features, with those deltas applied to
the finished predictions. This test refits that model on the real 2024 data and
asserts the number still lands.

Skipped automatically when data/processed/ has not been built, since those
files are gitignored. To enable:

    nbafantasy features && nbafantasy build-dataset && pytest

Tolerance is +/- 0.05 as specified in PRD-0. It is not zero because sklearn's
RandomForest with n_jobs=-1 accumulates tree predictions in thread-completion
order, so consecutive runs differ in the last couple of float digits. That is
far below what would move a rounded rank MAE, but it is the reason this is a
tolerance rather than an equality.
"""

import pytest

from nbafantasy.evaluation.rank_mae import load_common_set, score_ranks
from nbafantasy.modeling.predict_posthoc import predict_posthoc

from .conftest import needs_real_data

HEADLINE_MAE = 49.86
BASE_MAE = 51.68  # same model before the post-hoc injury adjustment
TOLERANCE = 0.05
COMMON_SET_SIZE = 170


@pytest.fixture(scope="module")
def common_set():
    return load_common_set()


@needs_real_data
def test_common_set_is_the_cohort_the_paper_reports(common_set):
    common, actual_ranks = common_set

    assert len(common) == COMMON_SET_SIZE
    assert all(name in actual_ranks for name in common)


@needs_real_data
def test_posthoc_injection_reproduces_the_headline(common_set):
    common, actual_ranks = common_set
    preds = predict_posthoc(apply_injury=True)
    mae, n = score_ranks(preds, "rank", common, actual_ranks)

    assert n == COMMON_SET_SIZE
    assert mae == pytest.approx(HEADLINE_MAE, abs=TOLERANCE), (
        f"post-hoc RF rank MAE moved to {mae} (expected {HEADLINE_MAE} +/- {TOLERANCE}). "
        "Something changed the model, the features, or the data."
    )


@needs_real_data
def test_the_adjustment_is_what_produces_the_improvement(common_set):
    """Guards the claim, not just the number: post-hoc injection must beat the base."""
    common, actual_ranks = common_set

    base_mae, _ = score_ranks(predict_posthoc(apply_injury=False), "rank", common, actual_ranks)
    adj_mae, _ = score_ranks(predict_posthoc(apply_injury=True), "rank", common, actual_ranks)

    assert base_mae == pytest.approx(BASE_MAE, abs=TOLERANCE)
    assert adj_mae < base_mae
