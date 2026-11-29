"""Data drift monitoring and slice-based performance analysis for MP055.

Computes:
1. Population Stability Index (PSI) with 10 bins for all numeric columns.
2. Identifies the most drifted feature between baseline (train) and production (later).
3. Evaluates Model v1 MAE segmented by section (Upper Garden, Lower Garden, River Side).
4. Identifies the worst-served estate section.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from src.mp055.clean import clean_flush_variants
from src.mp055.io_utils import load_csv, load_params


def compute_psi(expected: pd.Series, actual: pd.Series, num_bins: int = 10) -> float:
    """Calculate the Population Stability Index (PSI) across two distributions.

    Args:
        expected: Baseline/reference feature values (train.csv).
        actual: Production/new feature values (later.csv).
        num_bins: Target number of bins (deciles).

    Returns:
        float: Rounded PSI score.
    """
    percentiles = np.linspace(0, 100, num_bins + 1)
    bin_edges = np.percentile(expected.dropna(), percentiles)
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf
    bin_edges = np.unique(bin_edges)

    exp_counts, _ = np.histogram(expected, bins=bin_edges)
    act_counts, _ = np.histogram(actual, bins=bin_edges)

    exp_pct = exp_counts / len(expected)
    act_pct = act_counts / len(actual)

    # Apply smoothing epsilon to prevent log(0) or division by zero
    eps = 1e-4
    exp_pct = np.clip(exp_pct, eps, None)
    act_pct = np.clip(act_pct, eps, None)

    exp_pct = exp_pct / np.sum(exp_pct)
    act_pct = act_pct / np.sum(act_pct)

    psi_val = np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct))
    return float(round(psi_val, 4))


def run_drift_analysis() -> Tuple[Dict[str, float], str, Dict[str, float], str]:
    """Execute complete drift and group slice evaluation."""
    params = load_params("params.yaml")
    cleaned_train_path = params["data"]["cleaned_train_path"]
    later_path = params["data"]["raw_later_path"]

    df_train = load_csv(cleaned_train_path)
    df_later = load_csv(later_path)

    num_cols = [
        "worker_exp_yr",
        "rain_mm_week",
        "slope_deg",
        "temp_c",
        "bush_age_yr",
        "hours_worked",
    ]

    print("=" * 65)
    print("MP055 STAGE 4 - DRIFT & SLICE PERFORMANCE MONITORING")
    print("=" * 65)

    # 1. Compute PSI for all numeric features
    print("1. POPULATION STABILITY INDEX (PSI) [Cleaned train vs later]:")
    psi_results: Dict[str, float] = {}
    for col in num_cols:
        psi = compute_psi(df_train[col], df_later[col], num_bins=10)
        psi_results[col] = psi
        interpretation = "Stable (<0.1)" if psi < 0.1 else ("Moderate (0.1-0.2)" if psi <= 0.2 else "SIGNIFICANT DRIFT (>0.2)")
        print(f"   {col:16s}: {psi:.4f}  [{interpretation}]")

    most_drifted = max(psi_results, key=psi_results.get)
    print(f"\n   ==> Most Drifted Feature: {most_drifted} (PSI = {psi_results[most_drifted]:.4f})")

    # 2. Compute v1 MAE by section on later.csv
    print("\n2. MODEL v1 SLICE PERFORMANCE (MAE by Section on later.csv):")
    model_path = Path("models/model.joblib")
    if not model_path.exists():
        raise FileNotFoundError(f"Champion model not found at {model_path}")
    v1_model = joblib.load(model_path)

    features = num_cols + ["flush", "section"]
    X_later = df_later[features].copy()
    X_later["flush"] = clean_flush_variants(X_later["flush"])
    y_later = df_later["kg_per_worker"]

    df_later["pred_v1"] = v1_model.predict(X_later)

    mae_by_group: Dict[str, float] = {}
    sections = ["Upper Garden", "Lower Garden", "River Side"]
    for sec in sections:
        sec_mask = df_later["section"] == sec
        sec_df = df_later[sec_mask]
        if not sec_df.empty:
            mae_sec = float(round(mean_absolute_error(sec_df["kg_per_worker"], sec_df["pred_v1"]), 4))
            mae_by_group[sec] = mae_sec
            print(f"   {sec:16s}: {mae_sec:.4f} kg (n={len(sec_df)})")

    worst_group = max(mae_by_group, key=mae_by_group.get)
    print(f"\n   ==> Worst-Served Section: {worst_group} (MAE = {mae_by_group[worst_group]:.4f} kg)")
    print("=" * 65)

    return psi_results, most_drifted, mae_by_group, worst_group


if __name__ == "__main__":
    run_drift_analysis()
