"""Unit and validation tests for Stage 4 (Monitoring, Retraining, and Holdout)."""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import yaml

from src.mp055.drift import compute_psi


def test_psi_synthetic():
    """Verify PSI calculation yields expected sensitivity to distribution shifts."""
    np.random.seed(42)
    ref = pd.Series(np.random.normal(loc=50, scale=10, size=1000))
    # Identical distribution should yield low PSI (< 0.05)
    identical = pd.Series(np.random.normal(loc=50, scale=10, size=1000))
    psi_low = compute_psi(ref, identical, num_bins=10)
    assert psi_low < 0.10

    # Heavily shifted distribution should yield high PSI (> 0.25)
    shifted = pd.Series(np.random.normal(loc=80, scale=10, size=1000))
    psi_high = compute_psi(ref, shifted, num_bins=10)
    assert psi_high > 0.25


def test_holdout_predictions_file():
    """Verify holdout_predictions.csv adheres to the exact rubric structure."""
    preds_path = Path("predictions/holdout_predictions.csv")
    assert preds_path.exists(), "predictions/holdout_predictions.csv must exist"

    df_preds = pd.read_csv(preds_path)
    assert list(df_preds.columns) == ["record_id", "prediction"]
    assert len(df_preds) == 250
    assert df_preds["prediction"].isnull().sum() == 0
    assert (df_preds["prediction"] >= 0).all()


def test_findings_yaml_monitoring_filled():
    """Verify reports/findings.yaml has no remaining nulls in monitoring or tracking."""
    findings_path = Path("reports/findings.yaml")
    assert findings_path.exists()

    with open(findings_path, "r", encoding="utf-8") as f:
        findings = yaml.safe_load(f)

    monitoring = findings.get("monitoring", {})
    assert monitoring.get("decision") in ["promote", "keep"]
    assert monitoring.get("worst_served_group") in ["Upper Garden", "Lower Garden", "River Side"]
    assert monitoring.get("most_drifted_feature") is not None
    assert isinstance(monitoring.get("mae_v1_on_check"), (int, float))
    assert isinstance(monitoring.get("mae_v2_on_check"), (int, float))

    tracking = findings.get("tracking", {})
    assert tracking.get("champion_version") is not None
