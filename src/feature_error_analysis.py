import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_PATH = BASE_DIR / "models" / "feature_analysis_report.json"

import pandas as pd


def analyze_feature_errors(
    model,
    evaluation_data,
    target_column
):

    X = evaluation_data.drop(columns=[target_column])
    y_actual = evaluation_data[target_column]

    y_predicted = model.predict(X)

    # Create a dataset containing actual and predicted results

    results = X.copy()

    results["actual"] = y_actual.values
    results["predicted"] = y_predicted

    results["error_type"] = "Correct"

    results.loc[
        (results["actual"] == 1) &
        (results["predicted"] == 0),
        "error_type"
    ] = "False Negative"

    results.loc[
        (results["actual"] == 0) &
        (results["predicted"] == 1),
        "error_type"
    ] = "False Positive"

    # Compare feature averages by error type

    numeric_features = [
        "age",
        "monthly_charges",
        "tenure",
        "support_calls"
    ]

    numeric_analysis = results.groupby(
        "error_type"
    )[numeric_features].mean().round(2)

    # Compare categorical feature distributions

    contract_analysis = pd.crosstab(
        results["contract"],
        results["error_type"],
        normalize="columns"
    ).round(3)

    return {
        "numeric_feature_analysis": numeric_analysis,
        "contract_analysis": contract_analysis
    }

def save_feature_analysis_report(results):

    report = {
        "numeric_feature_analysis":
            results["numeric_feature_analysis"].to_dict(orient="index"),

        "contract_analysis":
            results["contract_analysis"].to_dict(orient="index")
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print(f"\nFeature analysis report saved to: {OUTPUT_PATH}")