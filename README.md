# nbafantasy — FOPC draft-rank projections for the NBA

Preseason fantasy draft rankings that combine a tree-model statistical baseline
with **First-Order Predicate Calculus (FOPC) knowledge modules** — hand-written
rule systems encoding injury history, age curves, and role/usage change into
per-player production adjustments.

The finding the project exists to report is about *injection timing*, not
architecture. Holding the model fixed at a Random Forest, applying the injury
FOPC deltas **after** prediction beats putting them in the training matrix:

| Configuration | Rank MAE (170-player common set) |
|---|---|
| **RF — post-hoc injury injection** | **49.86** |
| Old Projections (manual baseline) | 50.02 |
| RF — in-model injury FOPC | 51.97 |
| XGBoost — canonical, in-model FOPC | 53.01 |
| Vanilla RF (lags only, no FOPC) | 53.77 |

Full write-up: [`docs/paper/`](docs/paper/). Every number above is reproduced by
`nbafantasy evaluate`; see [`experiments/README.md`](experiments/README.md) for
which archived script produced which table.

## Setup

```bash
git clone <repo> && cd nba_fantasy_model
python -m venv venv && venv/Scripts/activate   # or: source venv/bin/activate
pip install -e .
```

Optional extras: `pip install -e ".[analysis]"` (SHAP diagnostics, paper
generation), `".[scraping]"` (beat-writer collection, descoped by PRD-5),
`".[dev]"` (pytest). `requirements.lock` pins the exact environment the paper's
numbers came from.

## Quickstart

```bash
nbafantasy features            # season aggregation, then injury -> age -> role FOPC
nbafantasy build-dataset       # modeling_training_data.csv + modeling_predict_2024.csv
nbafantasy train rf            # fits models/rf_*.joblib, writes in-model predictions
nbafantasy predict --posthoc-injury   # the 49.86 configuration
nbafantasy evaluate            # rank MAE for every model generation
```

Runs from any working directory — all paths resolve through
`nbafantasy.paths`. `nbafantasy features` requires `data/raw/` game logs; run
`nbafantasy collect` first on a clean machine, or keep the existing
`data/processed/` outputs and start at `build-dataset`.

The FOPC order is not cosmetic: injury → age → role → build-dataset. Running
them out of order does not error, it silently zero-fills the FOPC columns.
`nbafantasy features` is the reason that ordering now lives in code rather than
in a docstring.

## Layout

```
data/
  external/     third-party injury CSVs — tracked
  benchmarks/   Draft_Projection_Accuracy.xlsx, the eval truth — tracked
  raw/          fetched game logs, rosters, news — gitignored, see its README
  processed/    pipeline outputs — gitignored, see its README
models/         *.joblib — gitignored, rebuilt by `nbafantasy train`
reports/        training reports and result tables cited in the paper — tracked
docs/           PRDs, FOPC design notes, paper/ drafts
src/nbafantasy/
  paths.py      single source of truth for every filesystem location
  collect/      acquisition: game logs, rosters, news, beat writers
  features/     season aggregation, fantasy points, injury/age/role FOPC
  modeling/     build_dataset, train_rf, train_xgb, posthoc, predict_posthoc
  evaluation/   rank_mae, compare_models, shap_diagnostics
  cli.py        the `nbafantasy` entry point
scripts/        thin CLI wrappers only
experiments/    archived studies, read-only by convention — see its README
tests/          smoke tests + the 49.86 regression pin
```

Anything under `data/raw/`, `data/processed/`, or `models/` is regenerable;
each of those directories has a README naming the command that rebuilds it.
Anything tracked is either an input that cannot be refetched or a number the
paper cites.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

Three smoke tests run on checked-in fixtures (3 players × 3 seasons) and need
no data. `tests/test_regression_49_86.py` refits the headline model on the real
2024 data and asserts 49.86 ± 0.05; it skips automatically when
`data/processed/` has not been built.

That tolerance is not slack for model changes — it exists because sklearn's
RandomForest with `n_jobs=-1` sums tree outputs in thread-completion order, so
two runs of identical code differ around the 14th decimal place.

## Reproducibility notes

- `data/processed/rf_model_predictions_2024.csv` as committed before PRD-0
  scored **51.76**; refitting the same code on the same inputs now scores
  **51.97**. That drift predates the reorganization — it was present before any
  file moved — and affects only the in-model RF row, not the 49.86 headline,
  which reproduces exactly. Treat the checked-in artifact as historical and the
  `nbafantasy evaluate` output as current.
- The 2024 season is a strict holdout: it is never touched during feature
  search, model selection, or tuning. It is scored once, at the end, against
  `data/benchmarks/Draft_Projection_Accuracy.xlsx`.
