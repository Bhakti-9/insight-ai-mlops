from src.feature_error_analysis import (
    analyze_feature_errors,
    save_feature_analysis_report
)

import json

from src.model_diagnostics import (
    diagnose_classification_model,
    save_diagnostic_report
)

import joblib
import pandas as pd

from pathlib import Path

from src.model_evaluator import evaluate_classification_model


# 1. Define project paths

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "churn_baseline_model.pkl"

DATA_PATH = BASE_DIR / "data" / "customer_churn.csv"


# 2. Load the existing trained model

model = joblib.load(MODEL_PATH)


# 3. Load evaluation dataset

df = pd.read_csv(DATA_PATH)


# 4. Recreate the original test dataset

from sklearn.model_selection import train_test_split

X = df.drop(columns=["churn"])
y = df["churn"]

_, X_test, _, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

evaluation_data = X_test.copy()

evaluation_data["churn"] = y_test


# 5. Evaluate the model

result = evaluate_classification_model(
    model,
    evaluation_data,
    "churn"
)


# 6. Display evaluation results

print("\n========== INSIGHT AI MODEL EVALUATION ==========")

print("\nEvaluation Status:")
print(result["evaluation_status"])

print("\nTotal Samples:")
print(result["total_samples"])

print("\nPerformance Metrics:")

for metric, value in result["metrics"].items():
    print(f"{metric}: {value:.4f}")

print("\nConfusion Matrix:")
print(result["confusion_matrix"])

print("\nDetailed Classification Report:")
print(pd.DataFrame(result["classification_report"]).T)

# 7. Run model diagnostics

diagnostic_result = diagnose_classification_model(
    model,
    evaluation_data,
    "churn"
)

# 8. Save diagnostic report

save_diagnostic_report(diagnostic_result)

# 9. Display findings

print("\n========== MODEL DIAGNOSTICS ==========")

print(json.dumps(diagnostic_result, indent=4))

# 10. Run feature error analysis

feature_results = analyze_feature_errors(
    model,
    evaluation_data,
    "churn"
)
save_feature_analysis_report(feature_results)

print("\n========== FEATURE ERROR ANALYSIS ==========")

print("\nNumeric Feature Analysis:")
print(feature_results["numeric_feature_analysis"])

print("\nContract Analysis:")
print(feature_results["contract_analysis"])