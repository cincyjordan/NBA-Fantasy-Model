#!/usr/bin/env python3
"""
Compare XGBoost 2024 prediction targets to realized season totals.

Actuals convention in this repo: ``data/processed/season_level_dataset_{Y}.csv`` produced by
``nbafantasy.features.aggregate_season_level`` from ``game_level_dataset_{Y}.csv``, where ``Y``
is the season file suffix (e.g. ``2024`` for 2023-24 aggregated into ``season_level_dataset_2024.csv``).

Alternatively pass ``--actuals`` to any CSV containing at least PLAYER_ID plus:
  games_played, minutes_per_game, fantasy_pts_per_minute
(Renamed aliases are accepted; see NORMALIZE_MAPPINGS below.)

Predictions default: ``data/processed/xgb_model_predictions_2024.csv``

Example:
    python scripts/analyze_xgb_prediction_errors_2024.py
    python scripts/analyze_xgb_prediction_errors_2024.py \\
        --predictions data/processed/xgb_model_predictions_2024.csv \\
        --season-suffix 2024 \\
        --output data/processed/pred_vs_actual_errors_2024.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

NORMALIZE_MAPPING = {
    "player_id": "PLAYER_ID",
    "games_played": "games_played_actual",
    "minutes_per_game": "minutes_per_game_actual",
    "fantasy_pts_per_minute": "fantasy_pts_per_minute_actual",
}

REQUIRED_PRED_COLS = [
    "PLAYER_ID",
    "pred_games_played",
    "pred_minutes_per_game",
    "pred_fantasy_pts_per_minute",
]


def _repo_root() -> Path:
    from nbafantasy.paths import REPO_ROOT

    return REPO_ROOT


def _configure_stdio_utf8() -> None:
    """Use UTF-8 for printed tables so Windows consoles (cp1252) don't fail on names like Dončić."""
    for stream in (sys.stdout, sys.stderr):
        enc = getattr(stream, "encoding", None) or ""
        if enc.lower() != "utf-8":
            try:
                stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
            except (AttributeError, OSError, ValueError):
                pass


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    lower = {c.lower().replace(" ", "_"): c for c in out.columns}
    for src_key, dest in NORMALIZE_MAPPING.items():
        if dest in out.columns:
            continue
        # direct
        if src_key in lower:
            out = out.rename(columns={lower[src_key]: dest})
            continue
        # Player_ID
        if src_key == "player_id":
            for alt in ("player_id", "playerid"):
                if alt in lower:
                    out = out.rename(columns={lower[alt]: "PLAYER_ID"})
                    break
    if "PLAYER_ID" not in out.columns and "Player_ID" in out.columns:
        out = out.rename(columns={"Player_ID": "PLAYER_ID"})
    return out


def _require_columns(df: pd.DataFrame, cols: list[str], context: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise SystemExit(f"{context}: missing columns {missing}. Have: {list(df.columns)}")


def load_predictions(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = _normalize_columns(df)
    _require_columns(df, REQUIRED_PRED_COLS, f"Predictions file {path}")
    idnum = pd.to_numeric(df["PLAYER_ID"], errors="coerce")
    if idnum.isna().any():
        bad = df.loc[idnum.isna(), "PLAYER_ID"].head(5).tolist()
        raise SystemExit(f"Non-numeric PLAYER_ID in predictions (e.g. {bad})")
    df = df.copy()
    df["PLAYER_ID"] = idnum.astype(int)
    for c in ("pred_games_played", "pred_minutes_per_game", "pred_fantasy_pts_per_minute"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    dup = df["PLAYER_ID"].duplicated(keep=False)
    if dup.any():
        n = int(dup.sum())
        raise SystemExit(f"Predictions have duplicate PLAYER_ID rows ({n} rows). De-duplicate first.")
    return df


def load_actuals(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = _normalize_columns(df)
    need = ["PLAYER_ID", "games_played_actual", "minutes_per_game_actual", "fantasy_pts_per_minute_actual"]
    _require_columns(df, need, f"Actuals file {path}")
    df = df.copy()
    df["PLAYER_ID"] = pd.to_numeric(df["PLAYER_ID"], errors="coerce").astype(int)
    for c in need[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.drop_duplicates(subset=["PLAYER_ID"], keep="first")
    return df[["PLAYER_ID"] + need[1:]]


def build_error_table(
    preds: pd.DataFrame,
    actuals: pd.DataFrame,
    *,
    gp_abs_threshold: float,
    mpg_abs_threshold: float,
    fpm_abs_threshold: float,
) -> pd.DataFrame:
    name_col = "PLAYER_NAME" if "PLAYER_NAME" in preds.columns else None
    left_cols = ["PLAYER_ID"] + ([name_col] if name_col else []) + [
        "pred_games_played",
        "pred_minutes_per_game",
        "pred_fantasy_pts_per_minute",
    ]
    m = preds[left_cols].merge(actuals, on="PLAYER_ID", how="inner", validate="one_to_one")

    m["gp_error"] = m["pred_games_played"] - m["games_played_actual"]
    m["mpg_error"] = m["pred_minutes_per_game"] - m["minutes_per_game_actual"]
    m["fpm_error"] = m["pred_fantasy_pts_per_minute"] - m["fantasy_pts_per_minute_actual"]

    m["gp_driven"] = m["gp_error"].abs() > gp_abs_threshold
    m["mpg_driven"] = m["mpg_error"].abs() > mpg_abs_threshold
    m["fpm_driven"] = m["fpm_error"].abs() > fpm_abs_threshold

    return m


def main() -> None:
    _configure_stdio_utf8()
    root = _repo_root()
    default_pred = root / "data" / "processed" / "xgb_model_predictions_2024.csv"
    default_actual = root / "data" / "processed" / "season_level_dataset_2024.csv"

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--predictions",
        type=Path,
        default=default_pred,
        help=f"XGB predictions CSV (default: {default_pred})",
    )
    ap.add_argument(
        "--actuals",
        type=Path,
        default=None,
        help="Actual season totals CSV. If omitted, uses --season-suffix default file.",
    )
    ap.add_argument(
        "--season-suffix",
        type=str,
        default="2024",
        help="If --actuals not set, load data/processed/season_level_dataset_{suffix}.csv",
    )
    ap.add_argument(
        "--gp-threshold",
        type=float,
        default=15.0,
        help="Flag gp_driven when |gp_error| exceeds this (default: 15)",
    )
    ap.add_argument(
        "--mpg-threshold",
        type=float,
        default=5.0,
        help="Flag mpg_driven when |mpg_error| exceeds this (default: 5)",
    )
    ap.add_argument(
        "--fpm-threshold",
        type=float,
        default=0.15,
        help="Flag fpm_driven when |fpm_error| exceeds this (default: 0.15)",
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write full merged error table as CSV",
    )
    args = ap.parse_args()

    actuals_path = args.actuals
    if actuals_path is None:
        actuals_path = root / "data" / "processed" / f"season_level_dataset_{args.season_suffix}.csv"

    if not args.predictions.exists():
        raise SystemExit(f"Predictions file not found: {args.predictions}")
    if not actuals_path.exists():
        raise SystemExit(
            f"Actuals file not found: {actuals_path}\n"
            "  Build it from game logs: run nbafantasy.features.aggregate_season_level after placing "
            f"game_level_dataset_{args.season_suffix}.csv in data/processed, or pass --actuals."
        )

    preds = load_predictions(args.predictions)
    actuals = load_actuals(actuals_path)

    m = build_error_table(
        preds,
        actuals,
        gp_abs_threshold=args.gp_threshold,
        mpg_abs_threshold=args.mpg_threshold,
        fpm_abs_threshold=args.fpm_threshold,
    )

    n_pred_only = int(len(preds) - len(m))
    n_act_only = int(len(actuals) - len(m))
    print(
        f"Matched {len(m)} players on PLAYER_ID "
        f"({n_pred_only} prediction-only / {n_act_only} actual-only unmatched).",
        file=sys.stderr,
    )
    print(
        f"Thresholds -- gp_driven>|{args.gp_threshold:g}| "
        f"mpg_driven>|{args.mpg_threshold:g}| "
        f"fpm_driven>|{args.fpm_threshold:g}|",
        file=sys.stderr,
    )

    show_cols = [c for c in ("PLAYER_NAME", "PLAYER_ID") if c in m.columns]
    show_cols += [
        "pred_games_played",
        "games_played_actual",
        "pred_minutes_per_game",
        "minutes_per_game_actual",
        "pred_fantasy_pts_per_minute",
        "fantasy_pts_per_minute_actual",
        "gp_error",
        "mpg_error",
        "fpm_error",
        "gp_driven",
        "mpg_driven",
        "fpm_driven",
    ]
    show_cols = [c for c in show_cols if c in m.columns]

    pd.set_option("display.max_rows", 200)
    pd.set_option("display.width", 200)
    out_view = m[show_cols].sort_values("gp_error", ascending=True)
    print(out_view.to_string(index=False))

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        m.sort_values("gp_error", ascending=True).to_csv(args.output, index=False)
        print(f"\nWrote: {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
