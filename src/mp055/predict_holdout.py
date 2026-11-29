"""Generate final test predictions on holdout_features.csv using @champion model.

Per Student Handbook Section 10 & Problem Section 8:
Generates predictions/holdout_predictions.csv with exactly two columns:
record_id,prediction
"""

from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from src.mp055.clean import clean_flush_variants
from src.mp055.io_utils import load_csv, load_params


def generate_holdout_predictions() -> pd.DataFrame:
    """Generate and save holdout predictions using the active champion model."""
    params = load_params("params.yaml")
    holdout_path = Path(params["data"]["raw_holdout_path"])
    model_path = Path("models/model.joblib")
    out_dir = Path("predictions")
    out_path = out_dir / "holdout_predictions.csv"

    print("=" * 65)
    print("MP055 STAGE 4 - HOLDOUT SET INFERENCE")
    print("=" * 65)
    print(f"Loading holdout features from : {holdout_path}")
    print(f"Loading champion model from   : {model_path}")

    if not model_path.exists():
        raise FileNotFoundError(f"Champion model not found at {model_path}")
    if not holdout_path.exists():
        raise FileNotFoundError(f"Holdout features file not found at {holdout_path}")

    df_holdout = load_csv(holdout_path)
    print(f"Holdout dataset size         : {len(df_holdout)} records")

    features = [
        "worker_exp_yr",
        "rain_mm_week",
        "slope_deg",
        "temp_c",
        "bush_age_yr",
        "hours_worked",
        "flush",
        "section",
    ]

    X_holdout = df_holdout[features].copy()
    X_holdout["flush"] = clean_flush_variants(X_holdout["flush"])

    champion_model = joblib.load(model_path)
    raw_predictions = champion_model.predict(X_holdout)
    # Physically, leaf plucking cannot be negative; clip lower bound at 0.0
    predictions = np.clip(raw_predictions, 0.0, None)

    # Format exactly: record_id,prediction
    df_preds = pd.DataFrame({
        "record_id": df_holdout["record_id"],
        "prediction": predictions.round(4),
    })

    out_dir.mkdir(parents=True, exist_ok=True)
    df_preds.to_csv(out_path, index=False)

    print(f"Predictions saved to         : {out_path}")
    print(f"Total rows written           : {len(df_preds)}")
    print(f"Columns                      : {list(df_preds.columns)}")
    print(f"Sample preview:\n{df_preds.head(5)}")
    print("=" * 65)

    return df_preds


if __name__ == "__main__":
    generate_holdout_predictions()
