"""
Train XGBoost models for Option 2: games_played, minutes_per_game, fantasy_pts_per_minute.

- Training: uses modeling_training_data.csv from build_modeling_dataset.py (FEATURE_COLS).
- Models: one XGBRegressor per target; saved as xgb_*.joblib.
- games_played: when GAMES_PLAYED_USE_PRIOR_RESIDUAL is True, the model predicts
  ΔGP = games_played − gp_prior_blended; inference uses that reconstruction-only prior
  plus Δ (clipped to [0, 82]).
- Evaluation: in-sample + temporal expanding-window CV metrics.
- Predict 2024: writes xgb_model_predictions_2024.csv using modeling_predict_2024.csv.
"""

from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

from build_modeling_dataset import MODEL_FEATURE_COLS, TARGET_COLS

# Predict GP as prior + residual (see module docstring). Set env GP_PRIOR_RESIDUAL=0 for raw-GP baseline.
GAMES_PLAYED_USE_PRIOR_RESIDUAL = os.environ.get("GP_PRIOR_RESIDUAL", "1").lower() not in (
    "0",
    "false",
    "no",
)
GP_COL = "games_played"
GP_PRIOR_COL = "gp_prior_blended"
SEASON_COL = "target_season"


def _require_columns(df: pd.DataFrame, cols: list[str], *, path: Path, purpose: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"{path} is missing {missing}; required for {purpose}. Rebuild with build_modeling_dataset.py.")


def _reconstruct_gp(context: pd.DataFrame, delta: np.ndarray) -> np.ndarray:
    _require_columns(
        context,
        [GP_PRIOR_COL],
        path=Path("<in-memory>"),
        purpose="GP residual reconstruction",
    )
    prior = context[GP_PRIOR_COL].to_numpy(dtype=float)
    out = prior + np.asarray(delta, dtype=float)
    return np.clip(np.round(out), 0.0, 82.0)


def load_training_data(processed_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    path = processed_dir / "modeling_training_data.csv"
    if not path.exists():
        raise FileNotFoundError(f"Run build_modeling_dataset.py first: {path}")
    df = pd.read_csv(path)
    _require_columns(df, MODEL_FEATURE_COLS, path=path, purpose="XGBoost model features")
    _require_columns(df, TARGET_COLS, path=path, purpose="model targets")
    if GAMES_PLAYED_USE_PRIOR_RESIDUAL:
        _require_columns(
            df,
            [GP_PRIOR_COL],
            path=path,
            purpose="GP residual reconstruction; build_modeling_dataset.py must write gp_prior_blended",
        )
    _require_columns(df, [SEASON_COL], path=path, purpose="temporal CV splitting")
    X = df[MODEL_FEATURE_COLS].copy()
    y = df[TARGET_COLS].copy()
    context = df[[SEASON_COL, GP_PRIOR_COL]].copy()
    return X, y, context, df


def build_xgb(random_state: int = 42) -> XGBRegressor:
    return XGBRegressor(
        objective="reg:squarederror",
        n_estimators=600,
        learning_rate=0.03,
        max_depth=5,
        min_child_weight=3,
        subsample=0.9,
        colsample_bytree=0.85,
        reg_lambda=1.0,
        random_state=random_state,
        n_jobs=-1,
    )


def train_models(
    X: pd.DataFrame,
    y: pd.DataFrame,
    context: pd.DataFrame,
    model_dir: Path,
    random_state: int = 42,
) -> dict[str, XGBRegressor]:
    model_dir.mkdir(parents=True, exist_ok=True)
    models: dict[str, XGBRegressor] = {}
    for col in TARGET_COLS:
        reg = build_xgb(random_state=random_state)
        if col == GP_COL and GAMES_PLAYED_USE_PRIOR_RESIDUAL:
            y_fit = y[col] - context[GP_PRIOR_COL]
        else:
            y_fit = y[col]
        reg.fit(X, y_fit)
        models[col] = reg
        joblib.dump(reg, model_dir / f"xgb_{col}.joblib")
    return models


def evaluate_in_sample(
    models: dict[str, XGBRegressor],
    X: pd.DataFrame,
    y: pd.DataFrame,
    context: pd.DataFrame,
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for col in TARGET_COLS:
        raw = models[col].predict(X)
        if col == GP_COL and GAMES_PLAYED_USE_PRIOR_RESIDUAL:
            pred = _reconstruct_gp(context, raw)
        else:
            pred = raw
        out[col] = {
            "r2": float(r2_score(y[col], pred)),
            "mae": float(mean_absolute_error(y[col], pred)),
            "rmse": float(np.sqrt(mean_squared_error(y[col], pred))),
        }
    return out


def temporal_cv_splits(
    df: pd.DataFrame,
    season_col: str = SEASON_COL,
    min_train_seasons: int = 1,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Expanding-window temporal splits. Never lets future seasons inform past predictions.

    With target seasons [2020, 2021, 2022, 2023] and min_train_seasons=1:
        Fold 1: Train 2020, validate 2021
        Fold 2: Train 2020-2021, validate 2022
        Fold 3: Train 2020-2022, validate 2023
    """
    seasons = sorted(pd.to_numeric(df[season_col], errors="coerce").dropna().astype(int).unique())
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    season_values = pd.to_numeric(df[season_col], errors="coerce").astype("Int64")
    for i in range(min_train_seasons, len(seasons)):
        train_seasons = seasons[:i]
        val_season = seasons[i]
        train_idx = df.index[season_values.isin(train_seasons)].to_numpy()
        val_idx = df.index[season_values == val_season].to_numpy()
        if len(train_idx) > 0 and len(val_idx) > 0:
            splits.append((train_idx, val_idx))
    return splits


def _metric_name(col: str) -> str:
    if col == "games_played":
        return "gp"
    if col == "minutes_per_game":
        return "mpg"
    if col == "fantasy_pts_per_minute":
        return "fpm"
    return col


def evaluate_cv(
    X: pd.DataFrame,
    y: pd.DataFrame,
    context: pd.DataFrame,
    random_state: int = 42,
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]], list[dict[str, int | str]]]:
    splits = temporal_cv_splits(context, season_col=SEASON_COL, min_train_seasons=1)
    if len(splits) == 0:
        raise ValueError("Temporal CV produced no folds; need at least two target seasons.")

    per_target_scores: dict[str, dict[str, list[float]]] = {
        col: {"mae": [], "r2": []} for col in TARGET_COLS
    }
    per_season: dict[str, dict[str, float]] = {}
    fold_summaries: list[dict[str, int | str]] = []

    for train_idx, val_idx in splits:
        val_season = str(int(pd.to_numeric(context.loc[val_idx, SEASON_COL], errors="coerce").dropna().iloc[0]))
        fold_summaries.append(
            {
                "validation_season": val_season,
                "train_rows": int(len(train_idx)),
                "validation_rows": int(len(val_idx)),
            }
        )
        per_season[val_season] = {}

        for col in TARGET_COLS:
            reg = build_xgb(random_state=random_state)
            if col == GP_COL and GAMES_PLAYED_USE_PRIOR_RESIDUAL:
                y_fit = y.loc[train_idx, col] - context.loc[train_idx, GP_PRIOR_COL]
            else:
                y_fit = y.loc[train_idx, col]
            reg.fit(X.loc[train_idx], y_fit)

            raw = reg.predict(X.loc[val_idx])
            if col == GP_COL and GAMES_PLAYED_USE_PRIOR_RESIDUAL:
                pred = _reconstruct_gp(context.loc[val_idx], raw)
            else:
                pred = raw

            actual = y.loc[val_idx, col]
            mae = float(mean_absolute_error(actual, pred))
            r2 = float(r2_score(actual, pred))
            per_target_scores[col]["mae"].append(mae)
            per_target_scores[col]["r2"].append(r2)

            short = _metric_name(col)
            per_season[val_season][f"mae_{short}"] = mae
            per_season[val_season][f"r2_{short}"] = r2

    out: dict[str, dict[str, float]] = {}
    for col, scores in per_target_scores.items():
        out[col] = {
            "cv_mae_mean": float(np.mean(scores["mae"])),
            "cv_mae_std": float(np.std(scores["mae"])),
            "cv_r2_mean": float(np.mean(scores["r2"])),
            "cv_r2_std": float(np.std(scores["r2"])),
        }
    return out, per_season, fold_summaries


def predict_2024(processed_dir: Path, model_dir: Path) -> pd.DataFrame:
    path = processed_dir / "modeling_predict_2024.csv"
    if not path.exists():
        raise FileNotFoundError(f"Run build_modeling_dataset.py first: {path}")
    df = pd.read_csv(path)
    _require_columns(df, MODEL_FEATURE_COLS, path=path, purpose="XGBoost prediction features")
    if GAMES_PLAYED_USE_PRIOR_RESIDUAL:
        _require_columns(
            df,
            [GP_PRIOR_COL],
            path=path,
            purpose="GP residual reconstruction; build_modeling_dataset.py must write gp_prior_blended",
        )
    X = df[MODEL_FEATURE_COLS].copy()
    context = df[[GP_PRIOR_COL]].copy()
    out = df[["PLAYER_ID", "PLAYER_NAME"]].copy()
    for col in TARGET_COLS:
        mp = model_dir / f"xgb_{col}.joblib"
        if not mp.exists():
            raise FileNotFoundError(f"Train first: {mp}")
        reg = joblib.load(mp)
        raw = reg.predict(X)
        if col == GP_COL and GAMES_PLAYED_USE_PRIOR_RESIDUAL:
            out[f"pred_{col}"] = _reconstruct_gp(context, raw)
        else:
            out[f"pred_{col}"] = raw
    return out


def compare_with_rf_predictions(processed_dir: Path, xgb_pred: pd.DataFrame) -> dict[str, float] | None:
    rf_path = processed_dir / "rf_model_predictions_2024.csv"
    if not rf_path.exists():
        rf_path = processed_dir / "model_predictions_2024.csv"
    if not rf_path.exists():
        return None
    rf = pd.read_csv(rf_path)
    xcols = {f"pred_{c}": f"xgb_pred_{c}" for c in TARGET_COLS}
    rcols = {f"pred_{c}": f"rf_pred_{c}" for c in TARGET_COLS}
    m = xgb_pred.rename(columns=xcols).merge(
        rf[["PLAYER_ID"] + [f"pred_{c}" for c in TARGET_COLS]].rename(columns=rcols),
        on="PLAYER_ID",
        how="inner",
    )
    if m.empty or len(m) < 2:
        return None
    rows: dict[str, float] = {}
    for col in TARGET_COLS:
        a = m[f"xgb_pred_{col}"].astype(float)
        b = m[f"rf_pred_{col}"].astype(float)
        rows[f"{col}_corr_xgb_rf"] = float(np.corrcoef(a, b)[0, 1])
    return rows


def _git_commit() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
            .decode()
            .strip()
        )
    except Exception:
        return "unavailable"


def _lag_feature_coverage(df: pd.DataFrame) -> dict[str, int]:
    out: dict[str, int] = {}
    for col in ("gp_lag1", "gp_lag2", "gp_lag3"):
        if col in df.columns:
            out[f"{col}_notna"] = int(df[col].notna().sum())
            out[f"{col}_nonzero"] = int(df[col].fillna(0).ne(0).sum())
    return out


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    processed_dir = root / "data" / "processed"
    model_dir = root / "models"

    X, y, context, train_df = load_training_data(processed_dir)
    print(f"Training XGBoost: {len(X)} samples, {len(MODEL_FEATURE_COLS)} features")

    models = train_models(X, y, context, model_dir)
    print("Fitted XGBoost models (one per target).")

    in_sample_metrics = evaluate_in_sample(models, X, y, context)
    cv_metrics, per_season_cv, cv_folds = evaluate_cv(X, y, context)
    for fold in cv_folds:
        print(
            "Temporal CV fold: "
            f"train_rows={fold['train_rows']} "
            f"validation_season={fold['validation_season']} "
            f"validation_rows={fold['validation_rows']}"
        )

    pred_df = predict_2024(processed_dir, model_dir)
    pred_path = processed_dir / "xgb_model_predictions_2024.csv"
    pred_df.to_csv(pred_path, index=False)

    rf_comparison = compare_with_rf_predictions(processed_dir, pred_df)

    metrics = {
        "git_commit": _git_commit(),
        "training_date": datetime.now(timezone.utc).isoformat(),
        "n_training_rows": int(len(X)),
        "n_features": int(len(MODEL_FEATURE_COLS)),
        "feature_count": int(len(MODEL_FEATURE_COLS)),
        "feature_cols": MODEL_FEATURE_COLS,
        "games_played_head": (
            "prior_plus_residual_clip82"
            if GAMES_PLAYED_USE_PRIOR_RESIDUAL
            else "direct_regression"
        ),
        "cv_type": "temporal_expanding",
        "gp_prior_type": "blended_3yr_weighted",
        "lag_feature_coverage": _lag_feature_coverage(train_df),
        "in_sample": in_sample_metrics,
        "cv_temporal": cv_metrics,
        "per_season_cv": per_season_cv,
        "cv_folds": cv_folds,
        "rf_prediction_comparison_2024": rf_comparison,
        "predictions_file": str(pred_path),
    }
    metrics_path = root / "reports" / "xgb_training_report.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Saved predictions: {pred_path} ({len(pred_df)} players)")
    print(f"Saved report: {metrics_path}")


if __name__ == "__main__":
    main()
