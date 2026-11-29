"""Retraining and automated model promotion pipeline for MP055.

Workflow:
1. Chronologically sort later.csv by date.
2. Split later.csv into first 70% (retraining) and last 30% (holdout check).
3. Evaluate baseline model v1 on the last 30%.
4. Retrain model v2 on cleaned train.csv + first 70% of later.csv.
5. Evaluate retrained model v2 on the last 30%.
6. Evaluate client promotion rule: Promote v2 if MAE improvement >= 12%.
7. If promoted, register v2 in MLflow as @champion and export to models/model.joblib.
8. Automatically fill findings.yaml monitoring and tracking fields.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict
import joblib
import mlflow
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import yaml

from src.mp055.clean import clean_flush_variants
from src.mp055.drift import run_drift_analysis
from src.mp055.io_utils import load_csv, load_params, sha256_of

os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"


def run_retraining() -> Dict[str, Any]:
    """Execute retraining on train + 70% later, evaluate promotion, and update MLflow."""
    params = load_params("params.yaml")
    cleaned_train_path = params["data"]["cleaned_train_path"]
    later_path = params["data"]["raw_later_path"]
    raw_train_path = params["data"]["raw_train_path"]
    train_sha256 = sha256_of(raw_train_path)

    df_train = load_csv(cleaned_train_path)
    df_later = load_csv(later_path)

    # 1. Sort later.csv chronologically by date
    df_later["date"] = pd.to_datetime(df_later["date"])
    df_later = df_later.sort_values("date").reset_index(drop=True)

    n_later = len(df_later)
    split_idx = int(n_later * 0.70)
    later_70 = df_later.iloc[:split_idx].copy()
    later_30 = df_later.iloc[split_idx:].copy()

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
    target = "kg_per_worker"

    # 2. Evaluate Model v1 on the last 30%
    v1_model_path = Path("models/model.joblib")
    if not v1_model_path.exists():
        raise FileNotFoundError(f"Champion model not found at {v1_model_path}")
    v1_model = joblib.load(v1_model_path)

    X_check = later_30[features].copy()
    X_check["flush"] = clean_flush_variants(X_check["flush"])
    y_check = later_30[target]

    preds_v1 = v1_model.predict(X_check)
    mae_v1 = float(round(mean_absolute_error(y_check, preds_v1), 4))

    # 3. Retrain Model v2 on cleaned train + first 70% of later
    df_train_v2 = pd.concat([df_train, later_70], ignore_index=True)
    X_v2 = df_train_v2[features].copy()
    X_v2["flush"] = clean_flush_variants(X_v2["flush"])
    y_v2 = df_train_v2[target]

    num_cols = ["worker_exp_yr", "rain_mm_week", "slope_deg", "temp_c", "bush_age_yr", "hours_worked"]
    cat_cols = ["flush", "section"]
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_cols),
        ]
    )

    v2_model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", Ridge(alpha=1.0, random_state=42)),
    ])
    v2_model.fit(X_v2, y_v2)

    # 4. Evaluate Model v2 on the last 30%
    preds_v2 = v2_model.predict(X_check)
    mae_v2 = float(round(mean_absolute_error(y_check, preds_v2), 4))

    # 5. Evaluate Promotion Rule
    improvement = (mae_v1 - mae_v2) / mae_v1
    decision = "promote" if improvement >= 0.12 else "keep"

    print("=" * 65)
    print("MP055 STAGE 4 - MODEL RETRAINING & PROMOTION EVALUATION")
    print("=" * 65)
    print(f"Dataset Split      : 70% train ({len(later_70)} rows) | 30% check ({len(later_30)} rows)")
    print(f"Model v1 MAE       : {mae_v1:.4f} kg")
    print(f"Model v2 MAE       : {mae_v2:.4f} kg")
    print(f"Improvement        : {improvement * 100:.2f}% (Threshold: 12.00%)")
    print(f"Promotion Decision : {decision.upper()}")
    print("-" * 65)

    # 6. MLflow Tracking and Registration
    tracking_uri = "sqlite:///mlflow.db"
    mlflow.set_tracking_uri(tracking_uri)
    experiment_name = "mp055-tea-yield"
    mlflow.set_experiment(experiment_name)
    client = MlflowClient()

    with mlflow.start_run(run_name="retrain_v2_ridge") as run:
        run_id = run.info.run_id
        mlflow.log_param("data_sha256", train_sha256)
        mlflow.log_param("model_type", "Ridge")
        mlflow.log_param("version", "v2")
        mlflow.log_param("retrain_rows", len(df_train_v2))
        mlflow.log_metric("mae_v1_on_check", mae_v1)
        mlflow.log_metric("mae_v2_on_check", mae_v2)
        mlflow.log_metric("mae", mae_v2)
        mlflow.log_metric("improvement_pct", round(improvement * 100, 2))

        mlflow.sklearn.log_model(
            sk_model=v2_model,
            artifact_path="model",
            serialization_format="cloudpickle",
        )

    champion_version = 1
    if decision == "promote":
        registered_model_name = "mp055-model"
        model_uri = f"runs:/{run_id}/model"
        reg_model = mlflow.register_model(model_uri, registered_model_name)
        champion_version = int(reg_model.version)

        client.set_registered_model_alias(
            name=registered_model_name,
            alias="champion",
            version=str(champion_version),
        )
        print(f"Updated MLflow Registry: Registered v{champion_version} and assigned alias '@champion'.")

        # Export champion artifact for FastAPI production inference
        joblib.dump(v2_model, v1_model_path)
        print(f"Exported updated champion model pipeline to: {v1_model_path}")

    # 7. Execute drift analysis to gather PSI and group values
    psi_results, most_drifted, mae_by_group, worst_group = run_drift_analysis()

    # 8. Update findings.yaml and reports/findings.yaml
    findings_paths = [Path("reports/findings.yaml"), Path("findings.yaml")]
    for fpath in findings_paths:
        if fpath.exists():
            with open(fpath, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}

            # Update tracking
            if "tracking" not in data:
                data["tracking"] = {}
            data["tracking"]["champion_version"] = champion_version

            # Update monitoring
            if "monitoring" not in data:
                data["monitoring"] = {}
            data["monitoring"]["psi"] = psi_results
            data["monitoring"]["most_drifted_feature"] = most_drifted
            data["monitoring"]["mae_by_group"] = mae_by_group
            data["monitoring"]["worst_served_group"] = worst_group
            data["monitoring"]["mae_v1_on_check"] = mae_v1
            data["monitoring"]["mae_v2_on_check"] = mae_v2
            data["monitoring"]["decision"] = decision

            with open(fpath, "w", encoding="utf-8") as f:
                yaml.safe_dump(data, f, sort_keys=False)
            print(f"Successfully recorded monitoring results into: {fpath}")

    print("=" * 65)
    return {
        "mae_v1": mae_v1,
        "mae_v2": mae_v2,
        "improvement_pct": improvement * 100,
        "decision": decision,
        "champion_version": champion_version,
    }


if __name__ == "__main__":
    run_retraining()
