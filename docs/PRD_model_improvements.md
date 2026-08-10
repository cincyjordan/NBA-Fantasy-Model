# PRD: NBA Fantasy Model Improvement Program

**Author:** Jordan Johnson
**Date:** 2026-06-09
**Status:** Draft
**Baseline:** RF + post-hoc injury FOPC, Rank MAE 49.86 on the 170-player 2023-24 benchmark (`scripts/_rf_posthoc_test.py`); expert manual baseline 50.02; vanilla RF 54.77.

This program is organized as six independent PRDs. PRD-1 (evaluation harness) is a
**gate**: every other PRD defines success in terms of the rolling multi-season metric
PRD-1 produces, not the single-season 2023-24 number. Recommended sequencing:

```
PRD-1 (eval harness)
  ├── PRD-2 (availability-rate GP target + dedicated availability model)
  ├── PRD-3 (feature expansion)
  ├── PRD-4 (hyperparameter tuning)
  ├── PRD-5 (calibrated injury corrections + news extraction)
  └── PRD-6 (ranking objective + ensembling)   ← last; benefits from 2–5
```

---

## PRD-1: Multi-Season Rolling Evaluation Harness

### Problem

All headline results rest on a single evaluation season (2023-24) and a 0.16 MAE
margin over the expert baseline. A random permutation of 170 ranks has an expected
rank MAE of ~57; the entire model field (54.8 → 49.9) spans under 5 points of that
range. One season cannot distinguish a real 1-point improvement from luck. The RF
training script also uses shuffled `KFold` (`train_rf_model.py`, `evaluate_cv`),
which leaks future seasons into training folds, while XGB uses temporal expanding
CV — the two models are not currently compared under the same protocol.

### Goal

A single command that scores any model configuration on **every feasible holdout
season** (2021, 2022, 2023, 2024 season-end years) using strictly-prior training
data, and reports mean rank MAE with bootstrap confidence intervals. All subsequent
PRDs are accepted or rejected against this number.

### Success metrics

- Harness reproduces the published 2024 numbers (49.86 / 51.76 / 53.01 / 54.77)
  within ±0.05 when run with `--holdout 2024`.
- Reports rolling mean MAE ± 95% bootstrap CI per configuration.
- Both RF and XGB evaluated under identical temporal expanding CV.

### Scope

**In:** rolling backtest driver; bootstrap CIs; per-season player pools; top-K
weighted metrics (see FR-5). **Out:** any model/feature changes (other PRDs).

### Functional requirements

1. **FR-1 Rolling splits.** For each holdout season `T` in {2021, 2022, 2023, 2024}:
   train on target seasons `< T` (from `modeling_training_data.csv` filtered by
   `target_season`), predict season `T`, score against actual season-`T` ranks
   computed from `season_level_dataset_{T}.csv` (`total_fantasy_points` descending).
   Note `build_predict_2024` in `src/model/build_modeling_dataset.py` is hard-coded
   to 2024; generalize to `build_predict(target_year)`.
2. **FR-2 Per-season benchmark pools.** The 170-player common set only exists for
   2024 (intersection of `Draft_Projection_Accuracy.xlsx` sheets). For earlier
   holdouts, define the pool as "top-200 players by prior-season total fantasy
   points present in both prediction and actuals," and *also* report the 2024
   common-set number for continuity with the paper.
3. **FR-3 Bootstrap CIs.** Resample players within each holdout pool (10,000
   draws); report 95% CI on rank MAE and on the *difference* between any two
   configurations (paired bootstrap — same resampled players for both models).
4. **FR-4 Config registry.** Each evaluated configuration is a named entry
   (feature list, model type, GP head, injection mode) serialized to JSON so runs
   are reproducible; results appended to `data/processed/eval_history.csv`.
5. **FR-5 Top-weighted metrics.** Alongside rank MAE, report: rank MAE restricted
   to actual top-50 players, Spearman ρ, and NDCG@50. Drafting errors at rank 8
   and rank 155 are not equally costly; these metrics may re-order "best" configs.

### Technical design

- New: `src/model/rolling_eval.py` — split driver, scoring, bootstrap.
- New: `scripts/run_rolling_eval.py` — CLI: `--config <name>`, `--holdouts 2021-2024`.
- Modify: `build_modeling_dataset.py` — parameterize `build_predict_2024` →
  `build_predict(target_year)` (the per-season FOPC CSVs `injury_fopc_features_{y}.csv`,
  `age_fopc_features_{y}.csv`, `player_role_fopc_features_{y}.csv` already exist
  for all needed years).
- Modify: `train_rf_model.py` — replace shuffled `KFold` with the same expanding
  temporal CV used by `train_xgb_model.py` (keep season labels alongside X).
- Name matching: reuse the normalization logic from `scripts/_calc_common_mae.py`
  but key on `PLAYER_ID` wherever possible; names only for the 2024 xlsx sheets.

### Acceptance criteria

- [ ] `python scripts/run_rolling_eval.py --config rf_posthoc --holdouts 2024`
      reproduces 49.86 ± 0.05.
- [ ] Rolling results table for the four existing configs (vanilla RF, RF in-model,
      RF post-hoc, XGB) across all holdout seasons, with paired-bootstrap CIs.
- [ ] Documented finding: is RF post-hoc > expert baseline robust across seasons,
      or a 2024 artifact?

### Risks

- Early holdouts (2021) have only 1–2 training seasons → noisy; report but weight
  conclusions toward 2023/2024.
- 2024 actuals in the xlsx vs. `season_level_dataset_2024.csv` were verified equal
  for the 170 set; for other pools use the CSV as canonical.

**Effort:** ~2–3 days. **Dependencies:** none.

---

## PRD-2: Availability-Rate GP Target and Dedicated Availability Model

### Problem

GP is the documented bottleneck (temporal CV R² = −0.37). Two structural issues:

1. **Schedule contamination.** Training targets include 2019-20 (teams played
   64–75 games) and 2020-21 (72 games). The model regresses raw GP counts across
   72- and 82-game seasons — a 60-GP season means "healthy" in 2020-21 and
   "missed 22 games" in 2021-22. The lag features have the same distortion. The
   paper treats this as a reason not to extend the training window; it is actually
   a normalization bug with a direct fix.
2. **Wrong problem framing.** GP is a bounded count with a fat left tail (injury
   wipe-outs). Squared-error regression on the count, with post-hoc clipping to
   [0, 82] (`_reconstruct_gp` in `train_rf_model.py`), throws away the natural
   probabilistic structure: each scheduled game is a Bernoulli trial.

### Goal

Phase A: replace raw GP with availability rate everywhere. Phase B: replace the
GP regressor with a dedicated availability model producing a calibrated
probability-of-playing, making the residual head unnecessary.

### Success metrics

- Phase A: GP temporal CV R² improves from −0.37 (any positive movement validates
  the normalization); rolling rank MAE (PRD-1) does not degrade.
- Phase B: rolling rank MAE improves ≥ 1.0 point over Phase A with CI excluding 0;
  availability probabilities calibrated (Brier score / reliability curve reported).

### Scope

**In:** target normalization, lag normalization, expanded training window, beta-
binomial or classifier-based availability model. **Out:** injury feature content
(PRD-5), non-GP targets.

### Functional requirements

**Phase A — normalization (small, do first):**

1. **FR-1 Team schedule table.** Build `team_games_{season}.csv`: scheduled games
   per (team, season), derivable by counting distinct `Game_ID` per team
   abbreviation parsed from `MATCHUP` in `data/raw/player_game_logs_{y}.csv`.
2. **FR-2 Rate targets.** In `build_modeling_dataset.py`, add
   `avail_rate = games_played / team_games_scheduled` as the GP training target
   and emit `avail_lag1..3` replacing `gp_lag1..3` (keep raw GP columns for audit).
   At inference, `pred_GP = pred_avail_rate × 82`, clipped to [0, 82].
3. **FR-3 Extend the window.** With rates normalized, extend `SEASON_YEARS` back
   to 2015-16 (nba_api game logs are fetchable with the existing collection code
   in `src/collect/`). Target: grow training rows from 797 to ~1,800+. Add a
   `season_recency` feature (years before target) so the model can discount old
   eras itself rather than excluding them.

**Phase B — dedicated availability model:**

4. **FR-4 Beta-binomial head.** Model each player-season as `GP ~ Binomial(82, p)`
   with `p` predicted by a gradient-boosted classifier trained on per-game rows
   (player-game grain: played / did not play, ~18k rows per season from the game
   logs joined to team schedules) or, simpler first cut, a regressor on
   `avail_rate` with `logit` link. Features: availability lags, `gp_std_3yr`,
   age, injury-history burden (`days_missed_total`, `games_missed_max` — already
   in `FOPC_FEATURE_COLS`), minutes load (total minutes lag).
5. **FR-5 Shrinkage prior.** Apply empirical-Bayes shrinkage of predicted `p`
   toward the league mean availability (~0.80), weighted by career games — this
   replaces the residual head's stabilizing role with a principled mechanism.
6. **FR-6 Distribution output.** Persist `p` and the implied GP distribution
   quantiles (P10/P50/P90) per player — enables risk-adjusted draft ranking later.

### Technical design

- Modify: `src/model/build_modeling_dataset.py` (rate targets, longer window).
- New: `src/model/train_availability_model.py` (Phase B), mirroring the
  train/report structure of `train_rf_model.py`.
- Modify: `injury_fopc_postprocess.py` — post-hoc miss adjustment operates on
  `p` (probability scale) instead of GP counts: `p_adj = p × (1 − injury_extra_miss)`.
- The GP residual head (`GP_PRIOR_RESIDUAL` env flag) is retired once Phase B
  passes acceptance; the paper already shows its rank-MAE impact is neutral.

### Acceptance criteria

- [ ] Phase A: rolling eval shows no regression; GP temporal CV R² reported
      before/after normalization on identical splits.
- [ ] Phase B: rolling rank MAE improvement with paired-bootstrap CI excluding 0,
      or a documented negative result.
- [ ] Calibration plot: predicted availability decile vs. realized rate.

### Risks

- Older seasons (pre load-management era) may import bias even with rate
  normalization — mitigated by `season_recency` feature and ablation (window
  2015 vs. 2017 vs. 2019 start).
- Per-game grain classifier risks leakage if in-season injury info leaks into
  features; restrict all features to preseason-known values.

**Effort:** Phase A ~2 days; Phase B ~4–5 days. **Dependencies:** PRD-1.

---

## PRD-3: Feature Set Expansion

### Problem

The models see 13 lag/trend features derived from only three stats (GP, MPG, FPM)
plus 12 FOPC deltas. The raw game logs (`player_game_logs_{y}.csv`) contain the
full box score — FGA, FG3A, FTA, OREB/DREB, AST, STL, BLK, TOV, PTS, PLUS_MINUS —
all currently discarded by the season-level aggregation
(`season_level_dataset_{y}.csv` keeps only gp/mpg/fpm/totals). Raw age is not a
model feature at all (it enters only through hand-coded Age FOPC deltas, whose
ablation contribution was ~0.14 MAE). The paper attributes the single largest
historical gain (2.56 MAE) to richer historical features — this PRD continues
that highest-yield direction.

### Goal

Grow the feature matrix from 25 to ~60 preseason-known features across five
blocks, with a per-block ablation so each block earns its place.

### Success metrics

- Rolling rank MAE (PRD-1) improves ≥ 1.5 points over the PRD-2 baseline with CI
  excluding 0.
- Per-block ablation table (analogous to the paper's Table 4) attributing gains.

### Functional requirements — feature blocks

1. **FR-1 Demographics & career stage.** `age` (as of Oct 1 of target season),
   `seasons_in_league`, `career_minutes` (mileage), `draft_pick` if obtainable
   from `nba_api` `commonplayerinfo`. Lets trees learn the age curve directly;
   prediction: largely subsumes the Age FOPC module.
2. **FR-2 Box-score composition lags.** Per-minute lag-1 (and lag-2) rates for:
   PTS, REB, AST, STL, BLK, TOV, FG3A, FTA; plus shares of total fantasy value by
   category (`pts_share`, `reb_share`, `ast_share`, `stocks_share`). Rationale:
   per-minute repeatability differs by archetype (big-man rebounding is stabler
   than guard scoring); FPM alone hides this.
3. **FR-3 Role & usage.** `games_started_lag1`, `start_rate_lag1` (from game
   logs if starter flag available, else from `roster_roles_player_season_{y}.csv`),
   `fga_per_min_lag1` (usage proxy), `team_minutes_share_lag1`,
   `target_option_rank` fed directly as a numeric feature (currently bucketed
   into `rotation_certainty` in `_rotation_certainty`, `build_modeling_dataset.py`).
4. **FR-4 Within-season trajectory.** From game-level data: `mpg_last25_lag1`
   (MPG over final 25 games of the prior season), `mpg_delta_2h_1h_lag1`
   (second-half minus first-half MPG), `fpm_last25_lag1`. Captures breakouts and
   declines that season averages smear out.
5. **FR-5 Market priors (external data).** Preseason ADP (FantasyPros /
   Basketball Monster historical archives) and Vegas team win totals for each
   target season 2020–2024. ADP is a free ensemble of expert judgment; the model
   learns when to deviate from consensus rather than rebuilding it. Stored as
   `data/raw/adp_{season}.csv`, `data/raw/team_win_totals_{season}.csv` with a
   documented source per file.
6. **FR-6 Rookie support (stretch).** `build_training_data` drops players with no
   prior season (`gp_prior_blended` NaN check); rookies are absent from training
   and prediction. Add a minimal rookie path: draft slot + league-average
   availability prior, flagged `is_rookie`, so the production ranking covers the
   full draft pool even though the 170-player benchmark excludes them.

### Technical design

- Modify: `src/process/` season aggregation to emit the wider season-level table
  (new columns; keep existing ones unchanged for backward compatibility).
- Modify: `build_modeling_dataset.py` — extend `LAG_COLS`/`FEATURE_COLS`; feature
  blocks toggleable via a config dict so the PRD-1 registry can ablate them.
- New: `src/collect/fetch_adp.py`, `src/collect/fetch_win_totals.py` (or manual
  CSV drops with provenance noted in the file header — acceptable for v1).
- Leakage rule: every feature must be computable strictly before the target
  season's opening day. Enforce by construction (all blocks are lag-N or
  preseason-published values) and document per column in the dataset header.

### Acceptance criteria

- [ ] Block-level ablation (lags-only baseline → +each block → all blocks) on
      rolling eval; blocks that don't help with CI support are dropped.
- [ ] Age block vs. Age FOPC head-to-head: if raw age ≥ Age FOPC, retire the
      module from the production path (keep code for the paper's record).
- [ ] No feature uses information dated after the target season's opening day.

### Risks

- Historical ADP availability/licensing is the main uncertainty; if a season is
  missing, run that block's ablation on covered seasons only.
- 60 features on ~1,800 rows still overfit-prone → pairs with PRD-4 tuning.

**Effort:** ~4–6 days (FR-5 sourcing is the variance). **Dependencies:** PRD-1;
benefits from PRD-2's longer window.

---

## PRD-4: Hyperparameter Tuning Under Temporal CV

### Problem

No model in the project is tuned. `build_rf` (`train_rf_model.py:56`) is
`RandomForestRegressor(n_estimators=100)` — fully-grown trees (`max_depth=None`,
`min_samples_leaf=1`) on 797 rows, consistent with the observed in-sample 0.90 vs.
temporal CV −0.37 gap on GP. XGB hyperparameters are likewise defaults. Tuning is
the cheapest remaining MAE on the table.

### Goal

Tuned RF and XGB per component target, selected by temporal expanding CV, with the
2024 holdout never touched during search.

### Success metrics

- Rolling rank MAE improves ≥ 0.8 points over same-feature untuned baseline.
- Documented per-target best params checked into the training report JSONs.

### Functional requirements

1. **FR-1 Search protocol.** Optuna (or `RandomizedSearchCV` with a custom CV
   iterator) over expanding temporal splits *within training seasons only*
   (e.g., train ≤2021 → validate 2022; train ≤2022 → validate 2023). Objective:
   mean component MAE across folds; final check on rolling rank MAE. The 2024
   holdout is excluded from every search trial.
2. **FR-2 Search spaces.**
   - RF: `n_estimators` 300–1000, `max_depth` 3–12, `min_samples_leaf` 2–20,
     `max_features` {0.3–1.0}.
   - XGB: `max_depth` 2–6, `learning_rate` 0.01–0.2 (log), `n_estimators`
     200–2000 with early stopping on the temporal fold, `min_child_weight` 1–20,
     `subsample`/`colsample_bytree` 0.5–1.0, `reg_lambda` 0.1–50 (log).
   - Also trial `HistGradientBoostingRegressor` and LightGBM as drop-in
     candidates (native NaN handling matters: lag features are intentionally
     NaN for short-history players).
3. **FR-3 Per-target tuning.** GP/availability, MPG, FPM tuned independently —
   the paper shows they have very different signal-to-noise (CV R² 0.73 / 0.61 /
   −0.37), so one setting cannot fit all three.
4. **FR-4 Seed robustness.** Re-fit best config across 5 seeds; report MAE
   mean ± sd so PRD comparisons aren't seed noise.

### Technical design

- New: `src/model/tune_models.py` — shared search driver; per-target study;
  writes `data/processed/model/best_params_{model}_{target}.json`.
- Modify: `train_rf_model.py` / `train_xgb_model.py` — load best-params JSON if
  present, else current defaults (keeps old behavior reproducible).
- Budget: ~200 trials per (model, target); minutes-scale on this data size.

### Acceptance criteria

- [ ] Search never reads 2024 data (assert in the CV iterator).
- [ ] Tuned vs. untuned comparison on rolling eval with paired bootstrap.
- [ ] In-sample/CV R² gap for GP shrinks materially (regularization evidence).

### Risks

- 797 rows (pre-PRD-2 expansion) → overfitting the validation folds; mitigate
  with modest trial counts, wide `min_samples_leaf`, and seed-robustness check.

**Effort:** ~2 days. **Dependencies:** PRD-1; rerun after PRD-2/PRD-3 land.

---

## PRD-5: Empirically Calibrated, Wider-Coverage Injury Corrections

### Problem

The post-hoc injury correction is the project's best-performing idea (+1.82 MAE
on RF), but its magnitudes are hand-set rule-branch constants and its coverage is
tiny: `injury_fopc_features_2023.csv` flags **9 players** out of a ~250-player
pool (8 adjusted in the 2023-24 test). The injury data to calibrate magnitudes
empirically already exists in-repo (`nba_injuries_2018_2023*.csv`,
`NBA Player Injury Stats(1951 - 2023).csv`), and `data/raw/rotowire_news.csv`
plus the beat-writer corpus (77 articles) are unused for coverage expansion.

### Goal

(A) Replace hand-coded deltas with magnitudes estimated from historical recovery
data. (B) Triple flag coverage by LLM-extracting structured injury facts from
news text, feeding the existing FOPC predicate pipeline.

### Success metrics

- Coverage: ≥ 30 players with nonzero preseason injury signal for 2023-24
  (vs. 9 today), with per-player audit strings preserved.
- Rolling rank MAE improves ≥ 0.8 over PRD-2/3 baseline; specifically, MAE on
  the flagged-player subset improves (this is where the signal lives).
- Calibration table published: injury class → next-season expected games missed
  with sample sizes and shrinkage weights.

### Functional requirements

**Part A — empirical calibration:**

1. **FR-1 Recovery outcomes table.** Join historical IL events (2018–2023) to
   the *following* season's realized GP shortfall (`82_pace_GP − realized`,
   using PRD-2 rate normalization). Group by injury class (the existing
   predicates: Severe / Surgery / NearTrainingCamp / soft-tissue / other) ×
   age band. Output: mean shortfall, sd, n per cell.
2. **FR-2 Shrinkage.** Empirical-Bayes shrink cell means toward the global
   injured-player mean (cells like "Achilles, age 33" will have n < 5). The
   shrunken mean becomes `injury_extra_miss` for that branch — replacing the
   constants currently emitted by the rule branches.
3. **FR-3 Backward compatibility.** Keep rule branches and `RULE_BRANCH_REASONS`
   audit strings exactly as-is; only the emitted magnitudes change. The
   post-hoc application path (`apply_injury_fopc_to_predictions` in
   `injury_fopc_postprocess.py`) is unchanged.

**Part B — coverage expansion via news extraction:**

4. **FR-4 Extraction schema.** For each news item, extract:
   `{player_name, event_type (injury|surgery|recovery|load_mgmt), body_part,
   severity, event_date, expected_timeline_weeks, source_url, quote}`.
   Sources, in priority order: `data/raw/rotowire_news.csv` (structured-ish,
   already collected), then `beat_writer_articles_2023_24.csv`.
5. **FR-5 LLM extraction pass.** Batch extraction with the Claude API
   (claude-sonnet-4-6 class model is sufficient): one call per article,
   JSON-schema-constrained output, temperature 0. Persist raw responses for
   audit (`data/processed/news_injury_facts_{season}.csv`).
6. **FR-6 Entity resolution.** Match extracted `player_name` to `PLAYER_ID` via
   `data/processed/player_master.csv` (exact, then normalized/fuzzy with a
   manual-review file for non-exact matches — do not auto-accept fuzzy).
7. **FR-7 Merge into FOPC.** Extracted facts become additional injury *events*
   entering the existing predicate pipeline (so `PreSeasonRelevant`,
   `NearTrainingCamp`, etc. apply uniformly), de-duplicated against
   prosportstransactions events by (player, ±14 days, body part).
8. **FR-8 Beat-writer scraper: descope.** The per-outlet scraping effort
   (`scripts/_probe_*`, `_debug_*` — 15+ scripts) is paused; rotowire + LLM
   extraction is the cheaper path to the same signal. Revisit only if coverage
   targets are missed.

### Technical design

- New: `src/features/calibrate_injury_deltas.py` (Part A) →
  `data/processed/injury_delta_calibration.csv`.
- New: `src/features/extract_news_injuries.py` (Part B) — API batch driver with
  resumable checkpointing; cost estimate ~$1–5 for the current corpus.
- Modify: injury FOPC module to read calibrated magnitudes from the calibration
  CSV (with the old constants as fallback when a cell is missing).

### Acceptance criteria

- [ ] Calibration table with n ≥ 20 in the major (non-severe) cells.
- [ ] Extraction precision spot-check: 25 random extracted facts manually
      verified; ≥ 90% correct (player, event, date window).
- [ ] Rolling eval improvement on the flagged subset and overall; explicit
      before/after list of which players got adjusted for 2023-24.

### Risks

- Historical injury text labels are messy ("knee soreness" vs. "meniscus") —
  the class taxonomy must stay coarse (5–7 classes) to keep cells populated.
- News-derived events for *historical* seasons must respect the preseason
  cutoff: only articles dated before opening day of the target season.

**Effort:** Part A ~2–3 days; Part B ~3–4 days. **Dependencies:** PRD-1; PRD-2
Phase A (rate-normalized shortfall).

---

## PRD-6: Rank-Aware Objective and Model Ensembling

### Problem

The evaluation metric is rank MAE but every model minimizes squared error on
component values; component errors then compound through GP × MPG × FPM. The
paper's own injection-timing study proves RF and XGB make *different* errors —
which is exactly the condition under which averaging them helps — yet no ensemble
exists.

### Goal

Add (a) a direct learning-to-rank model on total fantasy value and (b) a blended
ensemble of RF, XGB, and the ranker, with blend weights selected on rolling eval.

### Success metrics

- Ensemble beats the best single model by ≥ 0.5 rolling rank MAE with CI
  excluding 0 (a smaller gain than other PRDs, priced accordingly — this is the
  polish layer).

### Functional requirements

1. **FR-1 Direct ranker.** `XGBRanker` (`rank:pairwise` or `rank:ndcg`) on the
   full PRD-3 feature matrix, target = within-season rank of realized total
   fantasy points, query groups = `target_season`. This optimizes ordering
   directly and is free to sacrifice point-estimate accuracy.
2. **FR-2 Component ensemble.** Average RF and XGB *component* predictions
   (GP/avail, MPG, FPM) before reconstruction; grid the RF:XGB weight in
   {0, 0.25, 0.5, 0.75, 1} on rolling eval (excluding 2024 until final report).
3. **FR-3 Rank blend.** Final ranking = weighted Borda blend of (component-
   ensemble rank, direct-ranker rank); blend weight selected the same way.
4. **FR-4 Post-hoc injury applies last.** The PRD-5 correction is applied to the
   ensemble's component predictions before final ranking — preserving the
   paper's key operational finding (late-breaking news without retrain).

### Technical design

- New: `src/model/train_ranker.py`, `src/model/ensemble.py`.
- All selection on pre-2024 holdouts; 2024 (and, when available, 2024-25 actuals)
  reported once as the confirmatory number.

### Acceptance criteria

- [ ] Ensemble weight-selection curve documented (guards against a single lucky
      weight).
- [ ] Final stack (ensemble + ranker blend + PRD-5 post-hoc) vs. current best
      49.86, on both rolling mean and the 2024 common set.

### Risks

- With only 3–4 query groups (seasons), `rank:ndcg` may be unstable →
  `rank:pairwise` is the safer default.
- Weight selection on few holdout seasons can overfit; keep the weight grid
  coarse and prefer 0.5 when within noise.

**Effort:** ~2–3 days. **Dependencies:** PRD-1; meaningful only after PRD-2/3/4.

---

## Program-level notes

- **Reporting discipline:** every PRD's headline claim is a *paired-bootstrap
  rolling-eval delta*, not a single-season MAE. The 2024 common-set number is
  reported for continuity with the paper but never used for selection.
- **Expected stack-up (rough, not additive guarantees):** PRD-2 ≈ 0.5–1.5,
  PRD-3 ≈ 1–2, PRD-4 ≈ 0.5–1, PRD-5 ≈ 0.5–1, PRD-6 ≈ 0.3–0.7 rank-MAE points.
  Realistic program target: best model from 49.86 → **45–47** on the 2024
  benchmark, with the more important outcome being a CI-backed margin over the
  50.02 expert baseline across multiple seasons.
- **Paper follow-up:** PRD-1's multi-season table and PRD-5's calibration table
  are publishable artifacts on their own and directly address the limitations
  section (4.3) of the current draft.
