import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp
def detect_custom_data_drift(
    reference_data,
    incoming_data,
    ignored_columns=None,
    p_value_threshold=0.05
):
    if reference_data.empty or incoming_data.empty:
        raise ValueError("Both datasets must contain rows.")
    ignored_columns = ignored_columns or []
    reference_columns = set(reference_data.columns) - set(ignored_columns)
    incoming_columns = set(incoming_data.columns) - set(ignored_columns)
    if reference_columns != incoming_columns:
        missing = sorted(reference_columns - incoming_columns)
        extra = sorted(incoming_columns - reference_columns)
        raise ValueError(
            f"Feature mismatch. Missing in incoming data: {missing}. "
            f"Unexpected features: {extra}."
        )
    results = []
    for feature in sorted(reference_columns):
        reference_series = reference_data[feature]
        incoming_series = incoming_data[feature]
        if (
            pd.api.types.is_numeric_dtype(reference_series)
            and pd.api.types.is_numeric_dtype(incoming_series)
        ):
            reference_values = reference_series.dropna()
            incoming_values = incoming_series.dropna()
            if len(reference_values) < 2 or len(incoming_values) < 2:
                continue
            statistic, p_value = ks_2samp(
                reference_values,
                incoming_values
            )
            test_name = "Kolmogorov-Smirnov"
            feature_type = "numerical"
        else:
            reference_values = reference_series.fillna(
                "__MISSING__"
            ).astype(str)
            incoming_values = incoming_series.fillna(
                "__MISSING__"
            ).astype(str)
            categories = sorted(
                set(reference_values) | set(incoming_values)
            )
            reference_counts = (
                reference_values.value_counts()
                .reindex(categories, fill_value=0)
            )
            incoming_counts = (
                incoming_values.value_counts()
                .reindex(categories, fill_value=0)
            )
            contingency_table = np.array([
                reference_counts.values,
                incoming_counts.values
            ])
            if len(categories) < 2:
                continue
            statistic, p_value, _, _ = chi2_contingency(
                contingency_table
            )
            test_name = "Chi-square"
            feature_type = "categorical"
        results.append({
            "feature": str(feature),
            "type": feature_type,
            "test": test_name,
            "statistic": float(statistic),
            "p_value": float(p_value),
            "drift_detected": bool(p_value < p_value_threshold)
        })
    drifted_features = [
        item["feature"]
        for item in results
        if item["drift_detected"]
    ]
    return {
        "status": "completed",
        "reference_rows": int(len(reference_data)),
        "incoming_rows": int(len(incoming_data)),
        "features_analyzed": len(results),
        "p_value_threshold": float(p_value_threshold),
        "drift_detected": bool(drifted_features),
        "drifted_features": drifted_features,
        "results": results,
        "limitations": [
            "Statistical drift does not necessarily mean model performance has degraded.",
            "P-values are sensitive to dataset size.",
            "This compares feature distributions, not prediction accuracy.",
            "The reference and incoming datasets should represent comparable populations."
        ]
    }
