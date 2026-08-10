# PRD-0: Project Reorganization and Repository Hygiene

**Author:** Jordan Johnson
**Date:** 2026-06-09
**Status:** Draft
**Relationship to other PRDs:** Independent of, but ideally executed *before*,
PRD-1–6 in `PRD_model_improvements.md` — every one of those PRDs creates new
modules, and they should land in the reorganized layout rather than the current
one.

---

## 1. Problem statement

The project works — it produced a paper with reproducible numbers — but its
organization actively taxes every future change. Concrete findings from a
repo audit (2026-06-09):

| # | Finding | Evidence |
|---|---------|----------|
| P1 | **`.gitignore` is UTF-16 encoded; git cannot parse it.** Every pattern in it is silently ignored. | 33,100 tracked files: 32,923 under `venv/`, 11,229 `__pycache__`/`.pyc` entries. Repo pack size **447 MiB**. |
| P2 | **The committed venv breaks portability and bloats every clone/push.** | `venv/Lib/site-packages/...` appears in `git status` for ordinary work. |
| P3 | **Root directory clutter.** | 4 loose data CSVs (`NBA Player Injury Stats(1951 - 2023).csv`, `nba_injuries_2018_2023*.csv`), 2 Word documents (paper drafts), and an **empty** `run_pipeline.py`. |
| P4 | **`scripts/` is 34 files with no lifecycle distinction.** ~22 are `_debug_*`/`_probe_*` one-offs from the beat-writer scraping effort. Critically, `scripts/_rf_posthoc_test.py` — the *best model in the paper* (MAE 49.86) — lives as an underscore-prefixed throwaway. | `ls scripts` |
| P5 | **`src/` subpackage boundaries are incoherent.** Scrapers live in both `src/collect/` and `src/data/`; `src/process/` holds a single file; `src/analysis/` mixes data collection (`nba_roster_source.py`) with feature logic (`roster_roles.py`); `src/model/test.py` is not a test. | `ls src/*` |
| P6 | **Imports are sibling-style with `sys.path` hacks.** `train_rf_model.py` does `from build_modeling_dataset import ...`; 10+ files manipulate `sys.path`. Scripts only run from specific working directories; nothing is installable. No `pyproject.toml`. | `grep -rl "sys.path" src scripts` |
| P7 | **`data/processed/` is a 78-file dumping ground** mixing canonical pipeline outputs, per-season FOPC files, model artifacts (`model/*.joblib`), experiment outputs, diagnostic logs (`_overlap_log.txt`), and the hand-maintained benchmark xlsx — with no way to tell which files are regenerable and which are precious. | `ls data/processed` |
| P8 | **No tests, no pinned dependencies, no top-level README, no working entry point.** `requirements.txt` is unpinned; `run_pipeline.py` is 0 bytes; pipeline order ("injury FOPC → age FOPC → role FOPC → build dataset") exists only as a docstring convention. | repo root |

The cost is real: the paper's key result is reachable only by knowing which
underscore script to run from which directory, and a fresh clone of the repo is
447 MiB that cannot be installed or executed.

## 2. Goals

1. A fresh `git clone` + `pip install -e .` + **one documented command** reproduces
   the paper's headline number (49.86) end-to-end.
2. Repo contains **< 300 tracked files** and **< 50 MiB** of history (post-cleanup).
3. Every file's role is inferable from its location: package code, CLI entry
   point, archived experiment, canonical data, or generated artifact.
4. Nothing that produced a number in the paper is lost — experiments are
   archived, not deleted.

### Non-goals

- No behavior or accuracy changes. This PRD moves and renames; model logic is
  untouched. (Guard: predictions byte-identical before/after, see §6.)
- No CI/CD setup beyond a local test command (can be a follow-up).

## 3. Target structure

```
nba_fantasy_model/
├── README.md                    # NEW: what this is, setup, how to reproduce 49.86
├── pyproject.toml               # NEW: package metadata, pinned deps, console entry points
├── .gitignore                   # REWRITTEN as UTF-8
├── data/
│   ├── external/                # third-party inputs, tracked (small): injury CSVs from root,
│   │   └── ...                  #   future ADP/Vegas files (PRD-3)
│   ├── raw/                     # scraped/fetched inputs — gitignored, regenerable via collect CLIs
│   ├── processed/               # pipeline outputs — gitignored, regenerable via pipeline CLI
│   └── benchmarks/              # small hand-curated eval truth, TRACKED:
│       └── Draft_Projection_Accuracy.xlsx
├── models/                      # *.joblib artifacts — gitignored
├── reports/                     # training reports, eval history, figures — tracked (small JSONs/CSVs)
├── docs/
│   ├── paper/                   # the two .docx drafts move here
│   ├── PRD_model_improvements.md
│   ├── PRD_project_reorganization.md
│   └── fopc*.md
├── src/
│   └── nbafantasy/              # the installable package (src-layout)
│       ├── __init__.py
│       ├── paths.py             # SINGLE source of truth for all data paths (expand existing src/utils/paths.py)
│       ├── collect/             # ALL acquisition: game logs, rosters, news, beat writers, injuries
│       ├── features/            # season aggregation, fantasy points, FOPC modules (injury/age/role)
│       ├── modeling/            # build_dataset, train_rf, train_xgb, posthoc, predict
│       ├── evaluation/          # rank MAE, common-set scoring, (future: rolling eval from PRD-1)
│       └── utils/
├── scripts/                     # ≤ 10 thin CLI wrappers only (argparse + one package call)
├── experiments/                 # archived one-off studies — tracked, READ-ONLY by convention
│   ├── README.md                # index: which experiment produced which paper table
│   ├── ablations/               # _ablate_fopc_modules.py, _residual_head_study.py, ...
│   ├── baselines/               # train_vanilla_baseline.py
│   └── beat_writer/             # coverage/gap/diagnosis scripts (descoped per PRD-5)
└── tests/                       # NEW: smoke + regression tests
```

### Module migration map (`src/`)

| Current | New home | Notes |
|---|---|---|
| `src/collect/*` | `nbafantasy/collect/` | unchanged role |
| `src/data/beat_writer_scraper.py`, `beat_writer_sources.py` | `nbafantasy/collect/beat_writer/` | merge into collect; `src/data/` dissolves |
| `src/analysis/nba_roster_source.py` | `nbafantasy/collect/` | it fetches data |
| `src/analysis/roster_roles.py`, `player_movement.py`, `offseason_enrichment.py` | `nbafantasy/features/` | they compute features; `src/analysis/` dissolves |
| `src/process/process_rotowire_by_season.py` | `nbafantasy/collect/` (or `features/` if it transforms) | `src/process/` dissolves |
| `src/features/*` | `nbafantasy/features/` | unchanged |
| `src/model/build_modeling_dataset.py` | `nbafantasy/modeling/build_dataset.py` | |
| `src/model/train_rf_model.py`, `train_xgb_model.py` | `nbafantasy/modeling/` | |
| `src/model/injury_fopc_postprocess.py` | `nbafantasy/modeling/posthoc.py` | |
| `src/model/ablate_fopc_rf.py`, `backtest_injury_posthoc.py` | `experiments/ablations/` | study code, not pipeline |
| `src/model/test.py` | review → delete (or rename to its actual purpose) | not a test |
| `src/utils/paths.py` | `nbafantasy/paths.py` | promoted; see FR-7 |

### Script disposition (all 34)

| Disposition | Scripts | Rationale |
|---|---|---|
| **Promote to package** | `_rf_posthoc_test.py` → `nbafantasy/modeling/predict_posthoc.py` + `scripts/predict.py` CLI; `_calc_common_mae.py`, `_calc_all_model_mae.py` → `nbafantasy/evaluation/` | The best model and the scoring logic are production code, not experiments. |
| **Keep as CLI wrappers** | `audit_player_ids.py`, `lookup_injury_fopc.py` | genuine operational tools |
| **Archive to `experiments/`** | `_ablate_fopc_modules.py`, `_residual_head_study.py`, `_gp_residual_mae_study.py`, `_compare_posthoc.py`, `train_vanilla_baseline.py`, `analyze_xgb_prediction_errors_2024.py`, `_write_paper.py` | each produced a paper table/number; must remain runnable for reproducibility; index them in `experiments/README.md` (e.g. "Table 4 ← ablations/_ablate_fopc_modules.py") |
| **Archive to `experiments/beat_writer/`** | `beat_writer_coverage_report.py`, `beat_writer_gap_report.py`, `beat_writer_zero_action_plan.py`, `compare_injury_beat_players.py`, `diagnose_beat_zero_quick.py`, `diagnose_beat_zero_writers.py` | effort descoped by PRD-5; keep findings |
| **Delete** (git history preserves them) | all 13 `_debug_*` + 3 `_probe_*` scripts | scraper-debugging scratch with no analytical output |

## 4. Functional requirements

### Phase 0 — Git hygiene (do first; everything else commits on top)

1. **FR-1 Fix `.gitignore`.** Rewrite as UTF-8 covering: `venv/`, `.venv/`,
   `__pycache__/`, `*.pyc`, `data/raw/`, `data/processed/`, `models/`,
   `*.joblib`, `.ipynb_checkpoints/`, OS junk (`Thumbs.db`, `.DS_Store`).
2. **FR-2 Untrack the venv and caches.** `git rm -r --cached venv` plus all
   `__pycache__`/`*.pyc`; single commit. This fixes the working tree but not
   history size.
3. **FR-3 History rewrite (recommended, optional).** Run `git filter-repo
   --path venv --invert-paths` (plus `__pycache__` paths) to shrink the 447 MiB
   pack to a sane size. Preconditions: full backup clone first; this rewrites
   all commit hashes, so any other clones/remotes must be re-cloned, and the
   remote needs a force-push. Solo project → low coordination cost. If
   declined, FR-2 alone is acceptable (history stays heavy but working tree is
   clean).
4. **FR-4 Decide tracked-data policy.** Tracked: `data/external/` (small,
   third-party, hard to refetch), `data/benchmarks/` (eval truth), `reports/`
   (small JSON/CSV summaries cited in the paper). Gitignored: `data/raw/`,
   `data/processed/`, `models/` — all regenerable; each gets a `.gitkeep` and a
   `README` line stating the command that regenerates it.

### Phase 1 — Root and data cleanup

5. **FR-5 Root files.** Move the 4 injury CSVs → `data/external/`; the 2 `.docx`
   files → `docs/paper/`; delete the empty `run_pipeline.py` (replaced in FR-9).
6. **FR-6 Triage `data/processed/` (78 files).** Classify every file:
   *canonical pipeline output* (season/game-level datasets, FOPC features,
   modeling CSVs, predictions) — stays, gitignored;
   *benchmark truth* (`Draft_Projection_Accuracy.xlsx`) → `data/benchmarks/`;
   *reports* (`*_training_report.json`, ablation/backtest result CSVs) →
   `reports/`; *diagnostic leftovers* (`_overlap_log.txt`,
   `beat_writer_zero_*`) → delete or `experiments/beat_writer/outputs/`.
   `data/processed/model/*.joblib` → `models/`.

### Phase 2 — Installable package

7. **FR-7 `pyproject.toml` + src-layout package** `nbafantasy`, installed with
   `pip install -e .`. Pin dependencies (`pip freeze` against the current venv
   → `requirements.lock`; keep a curated short list in `pyproject.toml`).
   Prune obviously unused deps while at it (the scraping stack —
   `playwright-stealth`, `browser_cookie3`, `cloudscraper`, `newspaper3k` —
   moves to an optional `[scraping]` extra since PRD-5 descopes beat-writer
   work).
8. **FR-8 Kill `sys.path` hacks and sibling imports.** All intra-project imports
   become absolute package imports (`from nbafantasy.modeling.build_dataset
   import FEATURE_COLS`). All path constants route through `nbafantasy/paths.py`
   (repo root discovered once; `DATA_RAW`, `DATA_PROCESSED`, `DATA_EXTERNAL`,
   `MODELS`, `REPORTS`). The existing `src/utils/paths.py` is the seed; today
   modules each re-derive `Path(__file__).resolve().parents[2]`.
9. **FR-9 Single pipeline entry point.** Replace the empty `run_pipeline.py`
   with a real CLI (console script `nbafantasy` via `pyproject.toml`,
   subcommands): `collect` (fetch logs/rosters/news), `features` (season
   aggregation + injury→age→role FOPC, enforcing the canonical order currently
   documented only in a docstring), `build-dataset`, `train [rf|xgb]`,
   `predict [--posthoc-injury]`, `evaluate`. The README quickstart becomes:
   `nbafantasy features && nbafantasy build-dataset && nbafantasy train rf &&
   nbafantasy predict --posthoc-injury && nbafantasy evaluate`.

### Phase 3 — Scripts and experiments triage

10. **FR-10 Execute the script disposition table** (§3). The promotion of
    `_rf_posthoc_test.py` into the package is the highest-value single move:
    the paper's best configuration becomes a supported `predict
    --posthoc-injury` path instead of scratch code.
11. **FR-11 `experiments/README.md` index.** One line per archived experiment:
    what it was, which paper table/number it produced, the command to re-run
    it. Archived experiments are updated only to fix imports broken by the
    reorg — no logic changes.

### Phase 4 — Reproducibility floor

12. **FR-12 Smoke tests** (`tests/`): (a) dataset build on checked-in fixture
    CSVs (3 players × 3 seasons) produces expected columns and row count;
    (b) `apply_injury_fopc_to_predictions` on a fixture matches hand-computed
    values; (c) rank-MAE scorer reproduces a known value from a fixture.
    Runner: `pytest` (add to dev extras).
13. **FR-13 Regression pin.** A test (or documented manual check) asserting the
    full pipeline on the real 2024 data reproduces rank MAE 49.86 ± 0.05 —
    this is the "reorg changed nothing" guarantee and doubles as the
    pre-flight check for PRD-1.
14. **FR-14 README.md** at root: project summary, paper abstract link, setup
    (`pip install -e .`), the quickstart command chain, directory map, and a
    pointer to `experiments/README.md` for paper-table provenance.

## 5. Migration plan (commit sequence)

Each phase is one or a few atomic commits; the repo works after every commit.

1. `chore: fix .gitignore encoding; untrack venv and caches` (FR-1, FR-2)
2. *(optional, coordinated)* history rewrite + force-push (FR-3)
3. `chore: move root data files and paper docs; remove empty run_pipeline.py` (FR-5)
4. `chore: triage data/processed into benchmarks/, reports/, models/` (FR-4, FR-6)
5. `refactor: src-layout package nbafantasy with pyproject` — `git mv` only,
   plus import rewrites; no logic edits (FR-7, FR-8)
6. `refactor: promote posthoc predictor and evaluation into package` (FR-10)
7. `chore: archive experiments with index; delete debug/probe scripts` (FR-10, FR-11)
8. `feat: nbafantasy CLI pipeline entry point` (FR-9)
9. `test: smoke tests and 49.86 regression pin; README` (FR-12–14)

Use `git mv` for every move so history follows files.

## 6. Acceptance criteria

- [ ] Fresh clone → `pip install -e .` → README quickstart reproduces
      `rf_model_predictions_2024.csv` and the post-hoc 49.86 (±0.05) with no
      manual `cd` into package directories and no `sys.path` edits.
- [ ] `git ls-files | wc -l` < 300; no `venv/` or `__pycache__` paths tracked.
- [ ] (If FR-3 executed) repo pack size < 50 MiB.
- [ ] Predictions produced by the reorganized pipeline are identical to a
      pre-reorg run captured before Phase 2 (byte-compare the prediction CSVs).
- [ ] Zero `sys.path` manipulation outside `experiments/` (grep-enforced).
- [ ] `pytest` green; every gitignored data directory has a README line naming
      its regeneration command.
- [ ] `experiments/README.md` maps every paper table to a runnable script.

## 7. Risks and mitigations

| Risk | Mitigation |
|---|---|
| History rewrite (FR-3) breaks other clones / remote | Backup clone first; solo repo so blast radius is small; FR-2 alone is the fallback. |
| Hidden working scripts depend on old paths (`data/processed/model/`, sibling imports) | Phase-2 commit is `git mv` + import rewrite only; the FR-13 regression pin and a repo-wide grep for old paths (`src/model`, `processed/model`) catch stragglers. |
| Deleting `_debug_*` scripts loses something useful | They remain in git history; the deletion commit message lists them by name for findability. |
| Gitignoring `data/processed/` orphans files the paper cites | FR-6 triage moves every cited artifact to tracked `reports/` or `data/benchmarks/` *before* the ignore rule lands. |
| Pinned deps drift from the committed venv | Generate `requirements.lock` from the venv *before* deleting it from tracking. |

## 8. Effort and sequencing

| Phase | Effort |
|---|---|
| 0 — Git hygiene | 0.5 day (plus history-rewrite coordination) |
| 1 — Root/data cleanup | 0.5 day |
| 2 — Package + imports | 1–1.5 days (mechanical but wide) |
| 3 — Scripts triage | 0.5 day |
| 4 — Tests + README + CLI | 1 day |
| **Total** | **~3.5–4 days** |

Recommended order relative to the improvement program: Phases 0–2 before
starting PRD-1 (the eval harness should be born inside `nbafantasy/evaluation/`);
Phases 3–4 can interleave with early PRD-1 work.
