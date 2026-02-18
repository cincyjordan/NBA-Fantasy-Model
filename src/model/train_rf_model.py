"""
Train Random Forest models for Option 2: games_played, minutes_per_game, fantasy_pts_per_minute.

- Training: uses modeling_training_data.csv (prior-season stats + injury=0).
- Three separate RandomForestRegressor models (one per target).
- Saves models to data/processed/model/ (joblib).
- Predict 2024: loads modeling_predict_2024.csv, applies injury features, writes predictions.
"""

from pathlib import Path
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import joblib

# Must match build_modeling_dataset.py
FEATURE_COLS = [
    "games_played_prior",
    "minutes_per_game_prior",
    "fantasy_pts_per_minute_prior",
    "max_P_production_drop",
    "max_P_minutes_cut",
    "max_P_extra_miss",
]
TARGET_COLS = ["games_played", "minutes_per_game", "fantasy_pts_per_minute"]


def load_training_data(processed_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load modeling_training_data.csv; return X and y."""
    path = processed_dir / "modeling_training_data.csv"
    if not path.exists():
        raise FileNotFoundError(f"Run build_modeling_dataset.py first: {path}")
    df = pd.read_csv(path)
    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COLS].copy()
    return X, y


def train_models(X: pd.DataFrame, y: pd.DataFrame, model_dir: Path, random_state: int = 42):
    """Train one RF per target; save to model_dir."""
    model_dir.mkdir(parents=True, exist_ok=True)

    models = {}
    for col in TARGET_COLS:
        reg = RandomForestRegressor(random_state=random_state, n_estimators=100)
        reg.fit(X, y[col])
        models[col] = reg
        joblib.dump(reg, model_dir / f"rf_{col}.joblib")
    return models


def evaluate_models(models: dict, X: pd.DataFrame, y: pd.DataFrame):
    """Print simple in-sample R² per target."""
    from sklearn.metrics import r2_score
    for col in TARGET_COLS:
        pred = models[col].predict(X)
        r2 = r2_score(y[col], pred)
        print(f"  {col}: R² = {r2:.4f}")


def predict_2024(processed_dir: Path, model_dir: Path) -> pd.DataFrame:
    """Load predict 2024 input, load models, return dataframe with predictions."""
    path = processed_dir / "modeling_predict_2024.csv"
    if not path.exists():
        raise FileNotFoundError(f"Run build_modeling_dataset.py first: {path}")
    df = pd.read_csv(path)
    X = df[FEATURE_COLS].copy()

    out = df[["PLAYER_ID", "PLAYER_NAME"]].copy()
    for col in TARGET_COLS:
        model_path = model_dir / f"rf_{col}.joblib"
        if not model_path.exists():
            raise FileNotFoundError(f"Train first: {model_path}")
        reg = joblib.load(model_path)
        out[f"pred_{col}"] = reg.predict(X)
    return out


def main():
    root = Path(__file__).resolve().parents[2]
    processed_dir = root / "data" / "processed"
    model_dir = processed_dir / "model"

    # Load training data
    X, y = load_training_data(processed_dir)
    print(f"Training: {len(X)} samples, features {list(FEATURE_COLS)}")

    # Train (no train/test split for this first pass; can add later)
    models = train_models(X, y, model_dir)
    print("Fitted Random Forest models (one per target).")

    # In-sample R²
    print("In-sample R²:")
    evaluate_models(models, X, y)

    # Predict 2024
    pred_df = predict_2024(processed_dir, model_dir)
    out_path = processed_dir / "model_predictions_2024.csv"
    pred_df.to_csv(out_path, index=False)
    print(f"Predictions saved: {out_path} ({len(pred_df)} players)")


if __name__ == "__main__":
    main()
