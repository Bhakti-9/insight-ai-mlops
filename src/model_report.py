import pandas as pd
import json
from datetime import datetime


# ==========================================
# 1. Load comparison results
# ==========================================

results_df = pd.read_csv(
    "models/model_comparison.csv"
)


# ==========================================
# 2. Find best model
# ==========================================

best_model_row = results_df.loc[
    results_df["F1 Score"].idxmax()
]


# ==========================================
# 3. Create report
# ==========================================

report = {
    "project": "AI-Powered Intelligent MLOps Assistant",

    "problem_type": "Binary Classification",

    "dataset": {
        "name": "customer_churn.csv",
        "target": "churn"
    },

    "models_evaluated": [
        "Logistic Regression",
        "Random Forest",
        "XGBoost"
    ],

    "best_model": {
        "name": best_model_row["Model"],
        "accuracy": round(
            float(best_model_row["Accuracy"]), 4
        ),
        "precision": round(
            float(best_model_row["Precision"]), 4
        ),
        "recall": round(
            float(best_model_row["Recall"]), 4
        ),
        "f1_score": round(
            float(best_model_row["F1 Score"]), 4
        )
    },

    "generated_at": datetime.now().isoformat()
}


# ==========================================
# 4. Save report
# ==========================================

with open(
    "models/baseline_report.json",
    "w"
) as file:

    json.dump(
        report,
        file,
        indent=4
    )


print("Baseline report generated successfully!")

print("\nBest Model:")
print(report["best_model"])