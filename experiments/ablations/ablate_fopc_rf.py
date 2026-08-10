"""
RF ablation study for rank MAE on 2024 projections.

Compares feature blocks on a fixed evaluation set using actual ranks from:
data/benchmarks/Draft_Projection_Accuracy.xlsx (XGBoost Model sheet).

Feature variants (FOPC CSV columns — per-module deltas + injury burden):
- core_priors_only
- +injury_fopc (+ duration features)
- +age_role
- full (matches modeling FEATURE_COLS)
"""

from __future__ import annotations

from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from nbafantasy.modeling.build_dataset import (
    AGE_FOPC_FEATURE_COLS,
    FEATURE_COLS,
    INJURY_FOPC_COLS,
    LAG_COLS,
    ROLE_FOPC_FEATURE_COLS,
    TARGET_COLS,
)

PRIOR_COLS = LAG_COLS

INJURY_BURDEN_COLS = [
    "days_missed_total",
    "days_missed_max",
    "games_missed_total",
    "games_missed_max",
]


def _norm_name(name: str) -> str:
    s = str(name).strip()
    s = re.sub(r"\s+(Jr\.?|Sr\.?|II|III|IV|V)$", "", s, flags=re.IGNORECASE)
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s


def _load_actual_ranks(benchmarks_dir: Path) -> pd.DataFrame:
    path = benchmarks_dir / "Draft_Projection_Accuracy.xlsx"
    df = pd.read_excel(path, sheet_name="XGBoost Model").iloc[:, :5].copy()
    df.columns = ["player", "projected_rank", "actual_rank", "rank_diff", "abs_diff"]
    df["actual_rank"] = pd.to_numeric(df["actual_rank"], errors="coerce")
    df = df.dropna(subset=["player", "actual_rank"]).copy()
    df["player_key"] = df["player"].map(_norm_name)
    out = (
        df[["player_key", "actual_rank"]]
        .drop_duplicates(subset=["player_key"], keep="first")
        .reset_index(drop=True)
    )
    return out


def _fit_predict_rf(
    train_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    feature_cols: list[str],
    random_state: int = 42,
) -> pd.DataFrame:
    X_train = train_df[feature_cols].copy()
    y_train = train_df[TARGET_COLS].copy()
    X_pred = pred_df[feature_cols].copy()

    out = pred_df[["PLAYER_ID", "PLAYER_NAME"]].copy()
    for target in TARGET_COLS:
        reg = RandomForestRegressor(
            random_state=random_state,
            n_estimators=200,
            min_samples_leaf=2,
            n_jobs=-1,
        )
        reg.fit(X_train, y_train[target])
        out[f"pred_{target}"] = reg.predict(X_pred)

    out["pred_total_proxy"] = (
        out["pred_games_played"]
        * out["pred_minutes_per_game"]
        * out["pred_fantasy_pts_per_minute"]
    )
    out["projected_rank"] = (
        out["pred_total_proxy"].rank(method="first", ascending=False).astype(int)
    )
    out["player_key"] = out["PLAYER_NAME"].map(_norm_name)
    return out


def _mae_on_actual_ranks(pred_rank_df: pd.DataFrame, actual_df: pd.DataFrame) -> tuple[float, int]:
    m = pred_rank_df.merge(actual_df, on="player_key", how="inner")
    m["abs_rank_err"] = (m["projected_rank"] - m["actual_rank"]).abs()
    return float(m["abs_rank_err"].mean()), int(len(m))


def main() -> None:
    from nbafantasy.paths import DATA_BENCHMARKS, DATA_PROCESSED, REPORTS

    processed_dir = DATA_PROCESSED

    train_df = pd.read_csv(processed_dir / "modeling_training_data.csv")
    pred_df = pd.read_csv(processed_dir / "modeling_predict_2024.csv")
    actual_df = _load_actual_ranks(DATA_BENCHMARKS)

    variants: list[tuple[str, list[str]]] = [
        ("core_priors_only", PRIOR_COLS),
        (
            "plus_injury_fopc",
            PRIOR_COLS + INJURY_FOPC_COLS + INJURY_BURDEN_COLS,
        ),
        (
            "plus_age_role",
            PRIOR_COLS + AGE_FOPC_FEATURE_COLS + ROLE_FOPC_FEATURE_COLS,
        ),
        ("full_fopc", FEATURE_COLS),
    ]

    rows = []
    for name, feat_cols in variants:
        pred_rank_df = _fit_predict_rf(train_df, pred_df, feat_cols)
        mae, n_eval = _mae_on_actual_ranks(pred_rank_df, actual_df)
        rows.append(
            {
                "variant": name,
                "n_features": len(feat_cols),
                "n_eval_players": n_eval,
                "rank_mae": mae,
            }
        )

    out = pd.DataFrame(rows).sort_values("rank_mae", ascending=True).reset_index(drop=True)
    out_path = REPORTS / "rf_fopc_ablation_rank_mae_2024.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)

    print(out.to_string(index=False))
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
