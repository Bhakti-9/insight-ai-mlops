
import json
from pathlib import Path

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)


# ---------------------------------------
# 1. Define project paths
# ---------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "customer_churn.csv"
MODEL_PATH = BASE_DIR / "models" / "churn_baseline_model.pkl"
BASELINE_PATH = BASE_DIR / "models" / "baseline_report.json"
REPORT_PATH = BASE_DIR / "models" / "performance_report.json"

# Flag a potential degradation when F1 drops by 10% or more
DEGRADATION_THRESHOLD = 0.10


# ---------------------------------------
# 2. Load dataset and baseline
# ---------------------------------------

df = pd.read_csv(DATA_PATH)

with open(BASELINE_PATH, "r", encoding="utf-8") as file:
    baseline_report = json.load(file)

baseline_model_name = baseline_report["best_model"]["name"]
baseline_f1 = baseline_report["best_model"]["f1_score"]

if baseline_model_name != "Logistic Regression":
    raise ValueError(
        "This script expects a Logistic Regression baseline."
    )

# ---------------------------------------
# 3. Recreate the original test split
# ---------------------------------------

X = df.drop("churn", axis=1)
y = df["churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

# ---------------------------------------
# 4. Load the saved baseline model
# ---------------------------------------

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        "Baseline model not found. Run train_model.py first."
    )

model = joblib.load(MODEL_PATH)

# ---------------------------------------
# 5. Evaluate on held-out test data
# ---------------------------------------

y_pred = model.predict(X_test)

current_metrics = {
    "accuracy": float(accuracy_score(y_test, y_pred)),
    "precision": float(
        precision_score(y_test, y_pred, zero_division=0)
    ),
    "recall": float(
        recall_score(y_test, y_pred, zero_division=0)
    ),
    "f1_score": float(
        f1_score(y_test, y_pred, zero_division=0)
    ),
}

current_f1 = current_metrics["f1_score"]

# ---------------------------------------
# 6. Compare baseline and current F1
# ---------------------------------------

if baseline_f1 > 0:
    relative_drop = (baseline_f1 - current_f1) / baseline_f1
else:
    relative_drop = 0.0

performance_degraded = (
    relative_drop >= DEGRADATION_THRESHOLD
)

# ---------------------------------------
# 7. Create performance report
# ---------------------------------------

report = {
    "model": baseline_model_name,
    "baseline_f1_score": float(baseline_f1),
    "current_metrics": current_metrics,
    "relative_f1_drop": float(relative_drop),
    "degradation_threshold": DEGRADATION_THRESHOLD,
    "performance_degraded": bool(performance_degraded),
    "evaluation_type": "held_out_test_set_validation",
    "note": (
        "This is a validation check, not a production monitoring "
        "result. Production monitoring requires new labelled data."
    ),
}

REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

with open(REPORT_PATH, "w", encoding="utf-8") as file:
    json.dump(report, file, indent=4)

# ---------------------------------------
# 8. Display results
# ---------------------------------------

print("\n========== PERFORMANCE MONITORING ==========")

print(f"Baseline F1-score : {baseline_f1:.4f}")
print(f"Current F1-score  : {current_f1:.4f}")
print(f"Relative F1 drop  : {relative_drop:.2%}")

print("\nCurrent model metrics:")

for metric, value in current_metrics.items():
    print(f"{metric}: {value:.4f}")

if performance_degraded:
    print("\nWARNING: Potential performance degradation detected!")
else:
    print("\nNo significant degradation flagged by the configured rule.")

print(f"\nReport saved to: {REPORT_PATH}")
