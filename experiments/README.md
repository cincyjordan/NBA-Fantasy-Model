# experiments/ — archived studies

Read-only by convention. Everything here produced a number or a table in the
paper (`docs/paper/`), so it must stay runnable, but none of it is part of the
pipeline. PRD-0 FR-11 updated these files for the reorganized imports and
paths only — no logic was changed.

All of them assume the package is installed (`pip install -e .`) and that the
pipeline has been run at least once, so `data/processed/` holds
`modeling_training_data.csv` and `modeling_predict_2024.csv`. Run them from
anywhere; they resolve paths through `nbafantasy.paths`.

## Index

| Paper artifact | Script | What it does |
|---|---|---|
| Table 2 — all model iterations on the 170-player common set | *(now in the package)* `nbafantasy evaluate` | Scores every prediction CSV plus the three workbook generations. Was `scripts/_calc_all_model_mae.py`; promoted to `nbafantasy/evaluation/compare_models.py` by FR-10. |
| Table 3 — vanilla baseline vs. full models | `baselines/train_vanilla_baseline.py` | Trains RF and XGB on lag features only (no FOPC, no residual head) to establish the pre-improvement floor. Writes `data/processed/vanilla_{rf,xgb}_predictions_2024.csv` and `reports/vanilla_baseline_report.json`. |
| Table 4 — per-module FOPC ablation | `ablations/_ablate_fopc_modules.py` | Drops one FOPC module at a time from the RF feature set and re-scores. |
| Table 4 (variant) — cumulative FOPC ablation | `ablations/ablate_fopc_rf.py` | Four nested feature sets (priors only → +injury → +age/role → full). Writes `reports/rf_fopc_ablation_rank_mae_2024.csv`. |
| Table 5 — GP residual head study | `ablations/_residual_head_study.py` | Residual head on vs. off, feature set held constant. |
| Table 5 (support) — GP residual MAE detail | `ablations/_gp_residual_mae_study.py` | Component-level MAE for the games-played head under both parameterizations. |
| Table 7 — injection timing, architecture held constant | *(now in the package)* `nbafantasy predict --posthoc-injury` | RF trained without injury deltas, adjusted post-hoc: **rank MAE 49.86**, the paper's headline. Was `scripts/_rf_posthoc_test.py`; promoted to `nbafantasy/modeling/predict_posthoc.py` by FR-10. |
| §3.7 support — XGB post-hoc backtest | `ablations/backtest_injury_posthoc.py` | Post-hoc injury adjustment on XGB across validation seasons 2021–2023. Writes `reports/injury_posthoc_backtest_2021_2023.csv`. |
| §3.7 support — XGB post-hoc vs canonical | `ablations/_compare_posthoc.py` | Compares the two XGB prediction files on the common set. |
| §4.2 — where the model goes wrong | `ablations/analyze_xgb_prediction_errors_2024.py` | Error breakdown for the 2024 XGB predictions by rank bucket and component. |
| The paper document itself | `_write_paper.py` | Regenerates `docs/paper/FOPC_Research_Paper_Core_Sections.docx`. Numbers are hard-coded in the script; it is a formatter, not a re-analysis. Needs the `analysis` extra (`pip install -e ".[analysis]"`). |

## beat_writer/

The beat-writer ingestion effort was descoped by PRD-5. Its diagnosis lives
here so the findings are not lost — chiefly that most configured writer/season
pairs returned zero usable articles.

| Script | What it does |
|---|---|
| `beat_writer_coverage_report.py` | Articles per team/season actually collected. |
| `beat_writer_gap_report.py` | Writer × season pairs with no coverage. |
| `beat_writer_zero_action_plan.py` | Ranks the zero-yield sources by what it would take to fix each. |
| `diagnose_beat_zero_quick.py` | Fast triage of why a source returned nothing. |
| `diagnose_beat_zero_writers.py` | Per-writer version of the same. |
| `compare_injury_beat_players.py` | Overlap between players named in beat articles and players with injury FOPC events — the check that showed the beat corpus added little over the injury CSV. |

`beat_writer/outputs/` holds the CSVs those scripts produced, kept as findings.
These scripts need the `scraping` extra (`pip install -e ".[scraping]"`).
