from pathlib import Path

import pytest

FIXTURE_PROCESSED = Path(__file__).parent / "fixtures" / "processed"


@pytest.fixture
def fixture_processed_dir() -> Path:
    """3 players x 3 seasons of season-level data plus matching FOPC exports."""
    return FIXTURE_PROCESSED


def real_data_available() -> bool:
    """True when the real pipeline outputs exist (they are gitignored)."""
    from nbafantasy.paths import BENCHMARK_XLSX, DATA_PROCESSED

    return (
        (DATA_PROCESSED / "modeling_training_data.csv").exists()
        and (DATA_PROCESSED / "modeling_predict_2024.csv").exists()
        and BENCHMARK_XLSX.exists()
    )


needs_real_data = pytest.mark.skipif(
    not real_data_available(),
    reason="requires the real pipeline outputs; run `nbafantasy features && nbafantasy build-dataset`",
)
