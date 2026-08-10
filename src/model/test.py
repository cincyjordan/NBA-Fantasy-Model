"""
SHAP + FOPC calibration diagnostics for saved XGB models.

Run from repo root:
  python src/model/test.py

Use this to see which FOPC outputs the model uses and whether higher FOPC
pressure lines up with worse outcomes (games / minutes / production).
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

_MODEL_DIR = Path(__file__).resolve().parent
_REPO = _MODEL_DIR.parents[1]
if str(_MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(_MODEL_DIR))

from build_modeling_dataset import (  # noqa: E402
    AGE_FOPC_FEATURE_COLS,
    FOPC_FEATURE_COLS,
    INJURY_DURATION_COLS,
    INJURY_FOPC_COLS,
    LAG_COLS,
    MODEL_FEATURE_COLS,
    ROLE_FOPC_FEATURE_COLS,
    TARGET_COLS,
)
from train_xgb_model import (  # noqa: E402
    GAMES_PLAYED_USE_PRIOR_RESIDUAL,
    GP_PRIOR_COL,
    _reconstruct_gp,
)

PROCESSED = _REPO / "data" / "processed"
MODEL_DIR = _REPO / "models"
OUT_DIR = _REPO / "reports" / "shap_diagnostics"


def _load_training() -> pd.DataFrame:
    path = PROCESSED / "modeling_training_data.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run build_modeling_dataset.py first.")
    return pd.read_csv(path)


def _mean_abs_shap(model, X: pd.DataFrame) -> pd.Series:
    import shap

    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(X[MODEL_FEATURE_COLS])
    return pd.Series(np.abs(values).mean(axis=0), index=MODEL_FEATURE_COLS).sort_values(ascending=False)


def _predict_target(model, target: str, df: pd.DataFrame) -> np.ndarray:
    raw = model.predict(df[MODEL_FEATURE_COLS])
    if target == "games_played" and GAMES_PLAYED_USE_PRIOR_RESIDUAL:
        return _reconstruct_gp(df[[GP_PRIOR_COL]], raw)
    return raw


def _actual_for_target(target: str, df: pd.DataFrame) -> np.ndarray:
    if target == "games_played" and GAMES_PLAYED_USE_PRIOR_RESIDUAL:
        return (df["games_played"] - df[GP_PRIOR_COL]).to_numpy(dtype=float)
    return df[target].to_numpy(dtype=float)


def _pred_for_target(target: str, model, df: pd.DataFrame) -> np.ndarray:
    if target == "games_played" and GAMES_PLAYED_USE_PRIOR_RESIDUAL:
        return model.predict(df[MODEL_FEATURE_COLS])
    return model.predict(df[MODEL_FEATURE_COLS])


def _print_shap_block(target: str, importance: pd.Series) -> None:
    print(f"\n{'=' * 60}")
    print(f"Target: {target}")
    if target == "games_played" and GAMES_PLAYED_USE_PRIOR_RESIDUAL:
        print("(Model fits delta_GP = games_played - gp_prior_blended; SHAP is on that residual.)")
    print(f"{'=' * 60}")

    lag_imp = importance.reindex(LAG_COLS).dropna().sum()
    fopc_imp = importance.reindex(
        [c for c in MODEL_FEATURE_COLS if c not in LAG_COLS]
    ).dropna().sum()
    total = lag_imp + fopc_imp
    print(f"\nImportance mass: lags {lag_imp:.4f} ({100 * lag_imp / total:.1f}%)  |  "
          f"FOPC {fopc_imp:.4f} ({100 * fopc_imp / total:.1f}%)")

    def _group(name: str, cols: list[str]) -> None:
        sub = importance.reindex(cols).dropna().sort_values(ascending=False)
        if sub.empty:
            return
        print(f"\n  {name}:")
        for feat, val in sub.items():
            print(f"    {feat:28s}  {val:.4f}")

    _group("Lag / history", LAG_COLS)
    _group("Injury FOPC", INJURY_FOPC_COLS)
    _group("Injury burden (counts)", INJURY_DURATION_COLS)
    _group("Age FOPC", AGE_FOPC_FEATURE_COLS)
    _group("Role FOPC", ROLE_FOPC_FEATURE_COLS)


def _fopc_coverage(df: pd.DataFrame) -> None:
    print(f"\n{'=' * 60}")
    print("FOPC signal coverage (training rows)")
    print(f"{'=' * 60}")
    n = len(df)
    for col in FOPC_FEATURE_COLS:
        s = pd.to_numeric(df[col], errors="coerce").fillna(0)
        nonzero = int((s != 0).sum())
        print(f"  {col:28s}  nonzero {nonzero:4d} / {n} ({100 * nonzero / n:.1f}%)")


def _fopc_bucket_calibration(
    target: str,
    df: pd.DataFrame,
    model,
    *,
    fopc_col: str,
    n_bins: int = 5,
) -> pd.DataFrame:
    """When FOPC col is high, does actual outcome move in the expected direction?"""
    work = df.copy()
    s = pd.to_numeric(work[fopc_col], errors="coerce").fillna(0)
    work["_fopc"] = s
    work["_actual"] = _actual_for_target(target, work)
    work["_pred"] = _pred_for_target(target, model, work)
    work["_pred_level"] = _predict_target(model, target, work)

    active = work[work["_fopc"] > 0].copy()
    if len(active) < 20:
        return pd.DataFrame()

    try:
        active["_bin"] = pd.qcut(active["_fopc"], q=min(n_bins, active["_fopc"].nunique()), duplicates="drop")
    except ValueError:
        return pd.DataFrame()

    rows = []
    for bin_label, grp in active.groupby("_bin", observed=True):
        rows.append(
            {
                "target": target,
                "fopc_feature": fopc_col,
                "bin": str(bin_label),
                "n": len(grp),
                "fopc_mean": float(grp["_fopc"].mean()),
                "actual_mean": float(grp["_actual"].mean()),
                "pred_residual_mean": float(grp["_pred"].mean()),
                "pred_level_mean": float(grp["_pred_level"].mean()),
                "actual_minus_pred": float(grp["_actual"].mean() - grp["_pred"].mean()),
            }
        )
    return pd.DataFrame(rows)


def _print_calibration_summary(cal: pd.DataFrame) -> None:
    if cal.empty:
        print("\n  (not enough nonzero rows for bucket calibration)")
        return
    for (target, feat), grp in cal.groupby(["target", "fopc_feature"]):
        print(f"\n  {target} | {feat}")
        for _, row in grp.iterrows():
            print(
                f"    bin n={int(row['n']):3d}  fopc_mean={row['fopc_mean']:.3f}  "
                f"actual={row['actual_mean']:.2f}  pred_resid={row['pred_residual_mean']:.2f}  "
                f"gap(actual-pred)={row['actual_minus_pred']:.2f}"
            )


def _tuning_hints(importance: pd.Series, cal: pd.DataFrame) -> None:
    print(f"\n{'=' * 60}")
    print("How to read this for FOPC tuning")
    print(f"{'=' * 60}")
    print(
        """
1. SHAP (mean |SHAP|): If a FOPC column is near zero, XGB barely uses it — either
   rescale/calibrate the rule outputs or accept that lags already explain that target.

2. Bucket calibration (nonzero rows only): For injury_extra_miss / injury_*_delta,
   higher bins should push actual GP residual DOWN (negative). If higher bins show
   positive actual_mean, the rule magnitudes or risk-to-P mapping are miscalibrated.

3. gap(actual-pred): Large positive gaps mean the model under-reacts; large negative
   gaps mean it over-reacts. Tune the FOPC rule that feeds that column.

4. Coverage: If a column is >95% zeros, SHAP will look weak even when rules are
   right — consider sparser triggers with stronger values when they fire.

5. games_played uses residual head — tune injury/age/role rules against
   (games_played - gp_prior_blended), not raw games_played.
"""
    )
    weak_fopc = importance.reindex(
        [c for c in MODEL_FEATURE_COLS if c not in LAG_COLS]
    ).sort_values()
    print("Lowest FOPC SHAP (candidates to strengthen or drop):")
    for feat, val in weak_fopc.head(5).items():
        print(f"  {feat}: {val:.4f}")

    if not cal.empty:
        miscal = []
        for (target, feat), grp in cal.groupby(["target", "fopc_feature"]):
            if "injury" not in feat and "extra_miss" not in feat:
                continue
            if len(grp) < 2:
                continue
            lo = grp.iloc[0]
            hi = grp.iloc[-1]
            if hi["fopc_mean"] > lo["fopc_mean"] and hi["actual_mean"] > lo["actual_mean"]:
                miscal.append(f"{feat} on {target}: higher FOPC -> higher outcome (expected down)")
        if miscal:
            print("\nPossible miscalibration (higher FOPC -> worse direction for availability):")
            for line in miscal[:8]:
                print(f"  - {line}")
        else:
            print("\nNo obvious inverted injury/availability buckets in this sample.")


def main() -> None:
    print(f"Repo root: {_REPO}")
    print(f"Models:    {MODEL_DIR}")
    df = _load_training()
    X = df[MODEL_FEATURE_COLS]
    print(f"Training rows: {len(df)}")

    _fopc_coverage(df)

    all_importance: dict[str, pd.Series] = {}
    cal_parts: list[pd.DataFrame] = []

    for target in TARGET_COLS:
        model_path = MODEL_DIR / f"xgb_{target}.joblib"
        if not model_path.exists():
            print(f"\nSkip {target}: missing {model_path}")
            continue
        model = joblib.load(model_path)
        imp = _mean_abs_shap(model, X)
        all_importance[target] = imp
        _print_shap_block(target, imp)

        for fopc_col in FOPC_FEATURE_COLS:
            part = _fopc_bucket_calibration(target, df, model, fopc_col=fopc_col)
            if not part.empty:
                cal_parts.append(part)

    print(f"\n{'=' * 60}")
    print("FOPC bucket calibration (nonzero rows, by target)")
    print(f"{'=' * 60}")
    cal = pd.concat(cal_parts, ignore_index=True) if cal_parts else pd.DataFrame()
    _print_calibration_summary(cal)

    if all_importance:
        gp_imp = all_importance.get("games_played")
        if gp_imp is not None:
            _tuning_hints(gp_imp, cal[cal["target"] == "games_played"] if not cal.empty else cal)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if all_importance:
        imp_df = pd.DataFrame(all_importance)
        imp_path = OUT_DIR / "mean_abs_shap_by_target.csv"
        imp_df.to_csv(imp_path)
        print(f"\nWrote {imp_path}")
    if not cal.empty:
        cal_path = OUT_DIR / "fopc_bucket_calibration.csv"
        cal.to_csv(cal_path, index=False)
        print(f"Wrote {cal_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
