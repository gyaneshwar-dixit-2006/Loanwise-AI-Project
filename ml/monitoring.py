"""
LoanWise AI - MLOps: Model Version Management, Performance & Data Drift Monitoring
"""
import json
from typing import Any

import numpy as np

from ml.train import ARTIFACTS_DIR, FEATURE_COLUMNS


def list_model_versions() -> list[dict[str, Any]]:
    """List all trained model versions and their metadata."""
    if not ARTIFACTS_DIR.exists():
        return []
    active_file = ARTIFACTS_DIR / "active_version.txt"
    active_version = active_file.read_text(encoding="utf-8").strip() if active_file.exists() else ""

    versions = []
    for item in sorted(ARTIFACTS_DIR.iterdir()):
        meta_file = item / "metadata.json"
        if item.is_dir() and meta_file.exists():
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            versions.append(
                {
                    "version": meta["version"],
                    "is_active": meta["version"] == active_version,
                    "trained_at": meta["trained_at"],
                    "best_model_name": meta["best_model_name"],
                    "dataset_size": meta["dataset_size"],
                    "model_comparison": meta["model_comparison"],
                }
            )
    return versions


def compute_data_drift(recent_records: list[dict[str, Any]], baseline_stats: dict[str, Any]) -> dict[str, Any]:
    """
    Compare recent production loan applications against training baseline
    using standardized mean shift (Z-score drift) per key numerical feature.
    """
    if not recent_records:
        return {
            "status": "Insufficient Data",
            "sample_count": 0,
            "drift_detected": False,
            "features": [],
        }

    monitored_cols = [
        "monthly_income",
        "existing_debt",
        "loan_amount",
        "credit_score",
        "dti_ratio",
        "income_to_loan_ratio",
    ]

    feature_drifts = []
    drift_detected = False

    for col in monitored_cols:
        if col not in baseline_stats:
            continue
        vals = [float(r[col]) for r in recent_records if col in r and r[col] is not None]
        if not vals:
            continue

        base_mean = baseline_stats[col]["mean"]
        base_std = max(baseline_stats[col]["std"], 1e-6)
        curr_mean = float(np.mean(vals))
        z_shift = abs(curr_mean - base_mean) / base_std

        if z_shift > 1.5:
            status = "High Drift"
            drift_detected = True
        elif z_shift > 0.75:
            status = "Moderate Drift"
        else:
            status = "Normal"

        feature_drifts.append(
            {
                "feature": col,
                "baseline_mean": round(base_mean, 2),
                "current_mean": round(curr_mean, 2),
                "z_score_shift": round(float(z_shift), 3),
                "status": status,
            }
        )

    return {
        "status": "Drift Detected" if drift_detected else "Healthy",
        "sample_count": len(recent_records),
        "drift_detected": drift_detected,
        "features": feature_drifts,
    }
