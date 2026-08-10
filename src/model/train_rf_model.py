"""
Train Random Forest models for Option 2: games_played, minutes_per_game, fantasy_pts_per_minute.

- Training: uses modeling_training_data.csv (FEATURE_COLS from build_modeling_dataset).
- Three RandomForestRegressor models (one per target); saved as rf_*.joblib.
- games_played: mirrors XGB when GP_PRIOR_RESIDUAL=1 (default): fit on residual vs prior;
  inference reconstructs prior + Δ clipped to [0, 82].
- Evaluation: in-sample R²/MAE/RMSE + 5-fold CV (same structure as train_xgb_model).
- Predict 2024: writes rf_model_predictions_2024.csv by default (use --output to override).

Examples:
    python src/model/train_rf_model.py
    python src/model/train_rf_model.py --predict-only
    python src/model/train_rf_model.py --output data/processed/rf_model_predictions_2024.csv
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate

from build_modeling_dataset import FEATURE_COLS, TARGET_COLS

REPO_ROOT = Path(__file__).resolve().parents[2]

GAMES_PLAYED_USE_PRIOR_RESIDUAL = os.environ.get("GP_PRIOR_RESIDUAL", "1").lower() not in (
    "0",
    "false",
    "no",
)
GP_COL = "games_played"
GP_PRIOR_COL = "gp_prior_blended"


def _require_columns(df: pd.DataFrame, cols: list[str], *, path: Path, purpose: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"{path} is missing {missing}; required for {purpose}. Rebuild with build_modeling_dataset.py.")


def _reconstruct_gp(context: pd.DataFrame, delta: np.ndarray) -> np.ndarray:
    _require_columns(context, [GP_PRIOR_COL], path=Path("<in-memory>"), purpose="GP residual reconstruction")
    prior = context[GP_PRIOR_COL].to_numpy(dtype=float)
    out = prior + np.asarray(delta, dtype=float)
    return np.clip(np.round(out), 0.0, 82.0)


def build_rf(random_state: int = 42) -> RandomForestRegressor:
    return RandomForestRegressor(random_state=random_state, n_estimators=100, n_jobs=-1)


def load_training_data(processed_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    path = processed_dir / "modeling_training_data.csv"
    if not path.exists():
        raise FileNotFoundError(f"Run build_modeling_dataset.py first: {path}")
    df = pd.read_csv(path)
    _require_columns(df, FEATURE_COLS, path=path, purpose="RandomForest model features")
    _require_columns(df, TARGET_COLS, path=path, purpose="model targets")
    if GAMES_PLAYED_USE_PRIOR_RESIDUAL:
        _require_columns(df, [GP_PRIOR_COL], path=path, purpose="GP residual reconstruction")
    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COLS].copy()
    context = df[[GP_PRIOR_COL]].copy()
    return X, y, context


def train_models(
    X: pd.DataFrame,
    y: pd.DataFrame,
    context: pd.DataFrame,
    model_dir: Path,
    random_state: int = 42,
) -> dict[str, RandomForestRegressor]:
    model_dir.mkdir(parents=True, exist_ok=True)
    models: dict[str, RandomForestRegressor] = {}
    for col in TARGET_COLS:
        reg = build_rf(random_state=random_state)
        if col == GP_COL and GAMES_PLAYED_USE_PRIOR_RESIDUAL:
            y_fit = y[col] - context[GP_PRIOR_COL]
        else:
            y_fit = y[col]
        reg.fit(X, y_fit)
        models[col] = reg
        joblib.dump(reg, model_dir / f"rf_{col}.joblib")
    return models


def evaluate_in_sample(
    models: dict[str, RandomForestRegressor],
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


def _evaluate_cv_gp_residual(
    X: pd.DataFrame,
    y_gp: pd.Series,
    context: pd.DataFrame,
    random_state: int = 42,
) -> dict[str, float]:
    kf = KFold(n_splits=5, shuffle=True, random_state=random_state)
    maes: list[float] = []
    r2s: list[float] = []
    for train_idx, test_idx in kf.split(X):
        X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
        ctx_tr, ctx_te = context.iloc[train_idx], context.iloc[test_idx]
        y_tr = y_gp.iloc[train_idx] - ctx_tr[GP_PRIOR_COL]
        y_te_actual = y_gp.iloc[test_idx]
        reg = build_rf(random_state=random_state)
        reg.fit(X_tr, y_tr)
        delta_te = reg.predict(X_te)
        pred_te = _reconstruct_gp(ctx_te, delta_te)
        maes.append(mean_absolute_error(y_te_actual, pred_te))
        r2s.append(r2_score(y_te_actual, pred_te))
    return {
        "cv_mae_mean": float(np.mean(maes)),
        "cv_mae_std": float(np.std(maes)),
        "cv_r2_mean": float(np.mean(r2s)),
        "cv_r2_std": float(np.std(r2s)),
    }


def evaluate_cv(
    X: pd.DataFrame,
    y: pd.DataFrame,
    context: pd.DataFrame,
    random_state: int = 42,
) -> dict[str, dict[str, float]]:
    cv = KFold(n_splits=5, shuffle=True, random_state=random_state)
    out: dict[str, dict[str, float]] = {}
    for col in TARGET_COLS:
        if col == GP_COL and GAMES_PLAYED_USE_PRIOR_RESIDUAL:
            out[col] = _evaluate_cv_gp_residual(X, y[col], context, random_state=random_state)
            continue
        reg = build_rf(random_state=random_state)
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


def predict_from_file(
    predict_csv: Path,
    model_dir: Path,
) -> pd.DataFrame:
    if not predict_csv.exists():
        raise FileNotFoundError(f"Predict input not found: {predict_csv}")
    df = pd.read_csv(predict_csv)
    _require_columns(df, FEATURE_COLS, path=predict_csv, purpose="RandomForest prediction features")
    if GAMES_PLAYED_USE_PRIOR_RESIDUAL:
        _require_columns(df, [GP_PRIOR_COL], path=predict_csv, purpose="GP residual reconstruction")
    X = df[FEATURE_COLS].copy()
    context = df[[GP_PRIOR_COL]].copy()
    id_cols = [c for c in ("PLAYER_ID", "PLAYER_NAME") if c in df.columns]
    out = df[id_cols].copy() if id_cols else pd.DataFrame()
    if "PLAYER_ID" not in out.columns:
        raise ValueError("predict CSV must include PLAYER_ID")
    for col in TARGET_COLS:
        mp = model_dir / f"rf_{col}.joblib"
        if not mp.exists():
            raise FileNotFoundError(f"Train first or use --predict-only after training: {mp}")
        reg = joblib.load(mp)
        raw = reg.predict(X)
        if col == GP_COL and GAMES_PLAYED_USE_PRIOR_RESIDUAL:
            out[f"pred_{col}"] = _reconstruct_gp(context, raw)
        else:
            out[f"pred_{col}"] = raw
    return out


def parse_args() -> argparse.Namespace:
    default_processed = REPO_ROOT / "data" / "processed"
    default_pred = default_processed / "rf_model_predictions_2024.csv"
    default_predict_input = default_processed / "modeling_predict_2024.csv"

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--predict-only",
        action="store_true",
        help="Load saved rf_*.joblib and write predictions only (no training/CV)",
    )
    p.add_argument(
        "--processed-dir",
        type=Path,
        default=default_processed,
        help=f"Directory with modeling CSVs (default: {default_processed})",
    )
    p.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="Where rf_*.joblib live (default: <repo>/models)",
    )
    p.add_argument(
        "--predict-input",
        type=Path,
        default=None,
        help=f"CSV with FEATURE_COLS for inference (default: {default_predict_input})",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help=f"Predictions CSV path (default: {default_pred})",
    )
    p.add_argument("--random-state", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    processed_dir = args.processed_dir.resolve()
    model_dir = (args.model_dir or (REPO_ROOT / "models")).resolve()
    predict_input = (args.predict_input or (processed_dir / "modeling_predict_2024.csv")).resolve()
    pred_path = (args.output or (processed_dir / "rf_model_predictions_2024.csv")).resolve()

    if args.predict_only:
        pred_df = predict_from_file(predict_input, model_dir)
        pred_path.parent.mkdir(parents=True, exist_ok=True)
        pred_df.to_csv(pred_path, index=False)
        print(f"Predict-only: wrote {pred_path} ({len(pred_df)} rows)")
        return

    X, y, context = load_training_data(processed_dir)
    print(
        f"Training RandomForest: {len(X)} samples, {len(FEATURE_COLS)} features; "
        f"GP mode={'prior+residual' if GAMES_PLAYED_USE_PRIOR_RESIDUAL else 'direct'}"
    )

    models = train_models(X, y, context, model_dir, random_state=args.random_state)
    print("Fitted RF models (one per target).")

    in_sample = evaluate_in_sample(models, X, y, context)
    cv_metrics = evaluate_cv(X, y, context, random_state=args.random_state)

    pred_df = predict_from_file(predict_input, model_dir)
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(pred_path, index=False)

    # Back-compat: older pipeline expected this filename
    legacy_path = processed_dir / "model_predictions_2024.csv"
    pred_df.to_csv(legacy_path, index=False)

    report = {
        "n_training_rows": int(len(X)),
        "n_features": int(len(FEATURE_COLS)),
        "feature_cols": FEATURE_COLS,
        "games_played_head": (
            "prior_plus_residual_clip82"
            if GAMES_PLAYED_USE_PRIOR_RESIDUAL
            else "direct_regression"
        ),
        "in_sample": in_sample,
        "cv_5fold": cv_metrics,
        "predictions_file": str(pred_path),
        "legacy_predictions_file": str(legacy_path),
    }
    report_path = REPO_ROOT / "reports" / "rf_training_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Saved predictions: {pred_path} ({len(pred_df)} players)")
    print(f"Also wrote legacy path: {legacy_path}")
    print(f"Saved report: {report_path}")


if __name__ == "__main__":
    main()
