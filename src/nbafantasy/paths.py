"""Single source of truth for every filesystem location the project reads or writes.

Before PRD-0 each module re-derived the repo root with
``Path(__file__).resolve().parents[2]``, which broke as soon as a file moved.
Import from here instead::

    from nbafantasy.paths import DATA_PROCESSED, MODELS

The repo root is discovered once, by walking up from this file until a
directory containing ``pyproject.toml`` is found. That works for an editable
install (the package still lives in the checkout) and falls back to the
src-layout position otherwise.
"""

from __future__ import annotations

from pathlib import Path

_PACKAGE_DIR = Path(__file__).resolve().parent


def _discover_repo_root() -> Path:
    for candidate in _PACKAGE_DIR.parents:
        if (candidate / "pyproject.toml").is_file():
            return candidate
    # src-layout fallback: <root>/src/nbafantasy/paths.py
    return _PACKAGE_DIR.parents[1]


REPO_ROOT = _discover_repo_root()

DATA_DIR = REPO_ROOT / "data"
DATA_RAW = DATA_DIR / "raw"
DATA_PROCESSED = DATA_DIR / "processed"
DATA_EXTERNAL = DATA_DIR / "external"
DATA_BENCHMARKS = DATA_DIR / "benchmarks"

MODELS = REPO_ROOT / "models"
REPORTS = REPO_ROOT / "reports"
EXPERIMENTS = REPO_ROOT / "experiments"

# The hand-curated eval truth the paper's rank-MAE numbers are scored against.
BENCHMARK_XLSX = DATA_BENCHMARKS / "Draft_Projection_Accuracy.xlsx"

# Back-compat aliases for the pre-PRD-0 names in src/utils/paths.py.
BASE_DIR = REPO_ROOT
RAW_DATA_DIR = DATA_RAW
PROCESSED_DATA_DIR = DATA_PROCESSED

_WRITABLE = (DATA_RAW, DATA_PROCESSED, MODELS, REPORTS)


def ensure_dirs() -> None:
    """Create the output directories. Call from CLI entry points, not at import."""
    for d in _WRITABLE:
        d.mkdir(parents=True, exist_ok=True)
