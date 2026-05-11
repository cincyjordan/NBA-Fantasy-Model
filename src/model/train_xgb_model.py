"""
Train XGBoost models for Option 2: games_played, minutes_per_game, fantasy_pts_per_minute.

- Training: uses modeling_training_data.csv from build_modeling_dataset.py (FEATURE_COLS).
- Models: one XGBRegressor per target; saved as xgb_*.joblib.
- games_played: when GAMES_PLAYED_USE_PRIOR_RESIDUAL is True, the model predicts
  ΔGP = games_played − games_played_prior; inference uses prior + Δ (clipped to [0, 82]).
- Evaluation: in-sample + 5-fold CV metrics (GP metrics are on reconstructed games played).
- Predict 2024: writes xgb_model_predictions_2024.csv using modeling_predict_2024.csv.
"""

from __future__ import annotations

import os
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate
from xgboost import XGBRegressor

from build_modeling_dataset import FEATURE_COLS, TARGET_COLS

# Predict GP as prior + residual (see module docstring). Set env GP_PRIOR_RESIDUAL=0 for raw-GP baseline.
GAMES_PLAYED_USE_PRIOR_RESIDUAL = os.environ.get("GP_PRIOR_RESIDUAL", "1").lower() not in (
    "0",
    "false",
    "no",
)
GP_COL = "games_played"
GP_PRIOR_COL = "games_played_prior"


def _reconstruct_gp(X: pd.DataFrame, delta: np.ndarray) -> np.ndarray:
    prior = X[GP_PRIOR_COL].to_numpy(dtype=float)
    out = prior + np.asarray(delta, dtype=float)
    return np.clip(np.round(out), 0.0, 82.0)


def load_training_data(processed_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    path = processed_dir / "modeling_training_data.csv"
    if not path.exists():
        raise FileNotFoundError(f"Run build_modeling_dataset.py first: {path}")
    df = pd.read_csv(path)
    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COLS].copy()
    return X, y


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
    model_dir: Path,
    random_state: int = 42,
) -> dict[str, XGBRegressor]:
    model_dir.mkdir(parents=True, exist_ok=True)
    models: dict[str, XGBRegressor] = {}
    for col in TARGET_COLS:
        reg = build_xgb(random_state=random_state)
        if col == GP_COL and GAMES_PLAYED_USE_PRIOR_RESIDUAL:
            y_fit = y[col] - X[GP_PRIOR_COL]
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
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for col in TARGET_COLS:
        raw = models[col].predict(X)
        if col == GP_COL and GAMES_PLAYED_USE_PRIOR_RESIDUAL:
            pred = _reconstruct_gp(X, raw)
        else:
            pred = raw
        out[col] = {
            "r2": float(r2_score(y[col], pred)),
            "mae": float(mean_absolute_error(y[col], pred)),
            "rmse": float(np.sqrt(mean_squared_error(y[col], pred))),
        }
    return out


def _evaluate_cv_gp_residual(
    X: pd.DataFrame,
    y_gp: pd.Series,
    random_state: int = 42,
) -> dict[str, float]:
    """5-fold CV on games_played with prior+residual reconstruction on the held-out fold."""
    kf = KFold(n_splits=5, shuffle=True, random_state=random_state)
    maes: list[float] = []
    r2s: list[float] = []
    for train_idx, test_idx in kf.split(X):
        X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
        y_tr = y_gp.iloc[train_idx] - X_tr[GP_PRIOR_COL]
        y_te_actual = y_gp.iloc[test_idx]
        reg = build_xgb(random_state=random_state)
        reg.fit(X_tr, y_tr)
        delta_te = reg.predict(X_te)
        pred_te = _reconstruct_gp(X_te, delta_te)
        maes.append(mean_absolute_error(y_te_actual, pred_te))
        r2s.append(r2_score(y_te_actual, pred_te))
    return {
        "cv_mae_mean": float(np.mean(maes)),
        "cv_mae_std": float(np.std(maes)),
        "cv_r2_mean": float(np.mean(r2s)),
        "cv_r2_std": float(np.std(r2s)),
    }


def evaluate_cv(X: pd.DataFrame, y: pd.DataFrame, random_state: int = 42) -> dict[str, dict[str, float]]:
    cv = KFold(n_splits=5, shuffle=True, random_state=random_state)
    out: dict[str, dict[str, float]] = {}
    for col in TARGET_COLS:
        if col == GP_COL and GAMES_PLAYED_USE_PRIOR_RESIDUAL:
            out[col] = _evaluate_cv_gp_residual(X, y[col], random_state=random_state)
            continue
        reg = build_xgb(random_state=random_state)
        scores = cross_validate(
            reg,
            X,
            y[col],
            cv=cv,
            scoring={"mae": "neg_mean_absolute_error", "r2": "r2"},
            n_jobs=-1,
        )
        out[col] = {
            "cv_mae_mean": float(-scores["test_mae"].mean()),
            "cv_mae_std": float(scores["test_mae"].std()),
            "cv_r2_mean": float(scores["test_r2"].mean()),
            "cv_r2_std": float(scores["test_r2"].std()),
        }
    return out


def predict_2024(processed_dir: Path, model_dir: Path) -> pd.DataFrame:
    path = processed_dir / "modeling_predict_2024.csv"
    if not path.exists():
        raise FileNotFoundError(f"Run build_modeling_dataset.py first: {path}")
    df = pd.read_csv(path)
    X = df[FEATURE_COLS].copy()
    out = df[["PLAYER_ID", "PLAYER_NAME"]].copy()
    for col in TARGET_COLS:
        mp = model_dir / f"xgb_{col}.joblib"
        if not mp.exists():
            raise FileNotFoundError(f"Train first: {mp}")
        reg = joblib.load(mp)
        raw = reg.predict(X)
        if col == GP_COL and GAMES_PLAYED_USE_PRIOR_RESIDUAL:
            out[f"pred_{col}"] = _reconstruct_gp(X, raw)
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


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    processed_dir = root / "data" / "processed"
    model_dir = processed_dir / "model"

    X, y = load_training_data(processed_dir)
    print(f"Training XGBoost: {len(X)} samples, {len(FEATURE_COLS)} features")

    models = train_models(X, y, model_dir)
    print("Fitted XGBoost models (one per target).")

    in_sample_metrics = evaluate_in_sample(models, X, y)
    cv_metrics = evaluate_cv(X, y)

    pred_df = predict_2024(processed_dir, model_dir)
    pred_path = processed_dir / "xgb_model_predictions_2024-NEW.csv"
    pred_df.to_csv(pred_path, index=False)

    rf_comparison = compare_with_rf_predictions(processed_dir, pred_df)

    metrics = {
        "n_training_rows": int(len(X)),
        "n_features": int(len(FEATURE_COLS)),
        "feature_cols": FEATURE_COLS,
        "games_played_head": (
            "prior_plus_residual_clip82"
            if GAMES_PLAYED_USE_PRIOR_RESIDUAL
            else "direct_regression"
        ),
        "in_sample": in_sample_metrics,
        "cv_5fold": cv_metrics,
        "rf_prediction_comparison_2024": rf_comparison,
        "predictions_file": str(pred_path),
    }
    metrics_path = processed_dir / "xgb_training_report.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Saved predictions: {pred_path} ({len(pred_df)} players)")
    print(f"Saved report: {metrics_path}")


if __name__ == "__main__":
    main()
