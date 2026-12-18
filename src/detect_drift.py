
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "customer_churn.csv"
REPORT_PATH = BASE_DIR / "models" / "drift_report.json"

# Drift detection settings
P_VALUE_THRESHOLD = 0.05
RANDOM_STATE = 42


def detect_drift():
    # 1. Load the dataset
    df = pd.read_csv(DATA_PATH)

    # 2. Create reference and incoming-data samples
    reference = df.sample(
        frac=0.7, random_state=RANDOM_STATE
    ).copy()

    incoming = df.drop(reference.index).copy()

    # 3. Simulate changes in incoming data for testing
    # This is only a demonstration of drift detection.
    rng = np.random.default_rng(RANDOM_STATE)

    incoming["monthly_charges"] = (
        incoming["monthly_charges"] * 1.25
    )

    incoming["support_calls"] = (
        incoming["support_calls"]
        + rng.integers(1, 3, size=len(incoming))
    )

    # Simulate a change in contract distribution
    incoming["contract"] = incoming["contract"].astype(str)
    incoming["contract"] = incoming["contract"].replace(
        {"Yearly": "Monthly", "Two Year": "Monthly"}
    )

    results = []

    # 4. Check numerical features using the KS test
    numerical_features = [
        "age",
        "monthly_charges",
        "tenure",
        "support_calls",
    ]

    for feature in numerical_features:
        statistic, p_value = ks_2samp(
            reference[feature],
            incoming[feature],
        )

        drift_detected = bool(
            p_value < P_VALUE_THRESHOLD
        )

        results.append({
            "feature": feature,
            "type": "numerical",
            "test": "Kolmogorov-Smirnov",
            "p_value": float(p_value),
            "drift_detected": drift_detected,
        })

    # 5. Check categorical features using the chi-square test
    categorical_features = ["contract"]

    for feature in categorical_features:
        categories = sorted(
            set(reference[feature].astype(str))
            | set(incoming[feature].astype(str))
        )

        reference_counts = (
            reference[feature]
            .astype(str)
            .value_counts()
            .reindex(categories, fill_value=0)
        )

        incoming_counts = (
            incoming[feature]
            .astype(str)
            .value_counts()
            .reindex(categories, fill_value=0)
        )

        contingency_table = np.array([
            reference_counts.values,
            incoming_counts.values,
        ])

        statistic, p_value, _, _ = chi2_contingency(
            contingency_table
        )

        drift_detected = bool(
            p_value < P_VALUE_THRESHOLD
        )

        results.append({
            "feature": feature,
            "type": "categorical",
            "test": "Chi-square",
            "p_value": float(p_value),
            "drift_detected": drift_detected,
        })

    # 6. Create the report
    drifted_features = [
        item["feature"]
        for item in results
        if item["drift_detected"]
    ]

    report = {
        "reference_rows": int(len(reference)),
        "incoming_rows": int(len(incoming)),
        "p_value_threshold": P_VALUE_THRESHOLD,
        "simulation_used": True,
        "drift_detected": bool(drifted_features),
        "drifted_features": drifted_features,
        "results": results,
    }

    # 7. Save the report
    REPORT_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    # 8. Display results
    print("\n========== DATA DRIFT REPORT ==========")
    print(f"Reference rows: {len(reference)}")
    print(f"Incoming rows: {len(incoming)}")
    print("\nFeature results:")

    for item in results:
        status = (
            "DRIFT DETECTED"
            if item["drift_detected"]
            else "No significant drift"
        )

        print(
            f"{item['feature']}: {status} "
            f"(p-value = {item['p_value']:.6f})"
        )

    print("\nDrifted features:", drifted_features)
    print(f"Report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    detect_drift()
