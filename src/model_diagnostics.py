
import json
from pathlib import Path

import pandas as pd

from sklearn.metrics import confusion_matrix, recall_score, precision_score


# ==========================================
# 1. Define project paths
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_PATH = BASE_DIR / "models" / "diagnostic_report.json"


# ==========================================
# 2. Define diagnostic function
# ==========================================

def diagnose_classification_model(
    model,
    evaluation_data,
    target_column,
    positive_label=1
):

    # Separate features and actual labels

    X = evaluation_data.drop(columns=[target_column])
    y_actual = evaluation_data[target_column]

    # Generate predictions

    y_predicted = model.predict(X)

    # Identify the negative class

    negative_labels = [
        label for label in pd.unique(y_actual)
        if label != positive_label
    ]

    if len(negative_labels) != 1:
        raise ValueError(
            "This diagnostic version supports binary classification only."
        )

    negative_label = negative_labels[0]

    # Calculate confusion matrix in a fixed label order

    matrix = confusion_matrix(
        y_actual,
        y_predicted,
        labels=[negative_label, positive_label]
    )

    tn, fp, fn, tp = matrix.ravel()

    # Calculate error rates

    total_actual_positive = tp + fn

    false_negative_rate = (
        fn / total_actual_positive
        if total_actual_positive > 0 else 0
    )

    # Calculate class-specific metrics

    positive_recall = recall_score(
        y_actual,
        y_predicted,
        pos_label=positive_label,
        zero_division=0
    )

    positive_precision = precision_score(
        y_actual,
        y_predicted,
        pos_label=positive_label,
        zero_division=0
    )

    # Prepare diagnostic findings

    findings = []

    if fn > 0:
        findings.append({
            "issue": "False Negatives Detected",
            "count": int(fn),
            "severity": "HIGH" if false_negative_rate >= 0.5 else "MEDIUM",
            "observation": (
                f"The model missed {fn} actual positive cases."
            )
        })

    if fp > 0:
        findings.append({
            "issue": "False Positives Detected",
            "count": int(fp),
            "severity": "MEDIUM",
            "observation": (
                f"The model incorrectly predicted {fp} negative cases as positive."
            )
        })

    if positive_recall < 0.5:
        findings.append({
            "issue": "Low Positive-Class Recall",
            "count": None,
            "severity": "HIGH",
            "observation": (
                f"Positive-class recall is only {positive_recall:.2%}. "
                "The model misses a substantial proportion of actual positive cases."
            )
        })

    # Build diagnostic report

    report = {

        "diagnostic_status": "completed",

        "problem_type": "binary_classification",

        "positive_label": str(positive_label),

        "confusion_matrix": {
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp)
        },

        "error_rates": {
            "false_negative_rate": float(false_negative_rate)
        },

        "positive_class_metrics": {
            "precision": float(positive_precision),
            "recall": float(positive_recall)
        },

        "findings": findings,

        "note": (
            "These findings describe observed prediction errors. "
            "They do not establish the underlying causes of those errors."
        )
    }

    return report


# ==========================================
# 3. Save diagnostic report
# ==========================================

def save_diagnostic_report(report):

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print(f"\nDiagnostic report saved to: {OUTPUT_PATH}")
