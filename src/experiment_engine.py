import pandas as pd
import json
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# ==========================================
# 1. Project paths and configuration
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "customer_churn.csv"

EXPERIMENT_DIR = BASE_DIR / "models" / "experiments"

EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. Load and split dataset
# ==========================================

def load_experiment_data():

    df = pd.read_csv(DATA_PATH)

    X = df.drop("churn", axis=1)
    y = df["churn"]

    # 70% training, 15% validation, 15% testing
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=42,
        stratify=y
    )

    X_validation, X_test, y_validation, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=42,
        stratify=y_temp
    )

    return (
        X_train,
        X_validation,
        X_test,
        y_train,
        y_validation,
        y_test
    )


# ==========================================
# 3. Create preprocessing pipeline
# ==========================================

def create_preprocessor():

    numeric_features = [
        "age",
        "monthly_charges",
        "tenure",
        "support_calls"
    ]

    categorical_features = ["contract"]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])


# ==========================================
# 4. Create candidate model
# ==========================================

def create_candidate_model(class_weight=None):

    pipeline = Pipeline([
        ("preprocessor", create_preprocessor()),

        ("model", LogisticRegression(
            max_iter=1000,
            class_weight=class_weight
        ))
    ])

    return pipeline

# ==========================================
# 5. Evaluate candidate model
# ==========================================

def evaluate_candidate(model, X, y, threshold=0.5):

    probabilities = model.predict_proba(X)[:, 1]

    predictions = (probabilities >= threshold).astype(int)

    return {
        "accuracy": round(accuracy_score(y, predictions), 4),
        "precision": round(
            precision_score(y, predictions, zero_division=0), 4
        ),
        "recall": round(
            recall_score(y, predictions, zero_division=0), 4
        ),
        "f1_score": round(
            f1_score(y, predictions, zero_division=0), 4
        )
    }


# ==========================================
# 6. Run experiments
# ==========================================

def run_experiments():

    (
        X_train,
        X_validation,
        X_test,
        y_train,
        y_validation,
        y_test
    ) = load_experiment_data()

    experiments = []

    configurations = [
        {"name": "Baseline Configuration", "class_weight": None},
        {"name": "Balanced Class Weight", "class_weight": "balanced"}
    ]

    thresholds = [0.3, 0.4, 0.5, 0.6]

    for config in configurations:

        model = create_candidate_model(config["class_weight"])

        model.fit(X_train, y_train)

        for threshold in thresholds:

            metrics = evaluate_candidate(
                model,
                X_validation,
                y_validation,
                threshold
            )

            experiments.append({
                "experiment": config["name"],
                "class_weight": config["class_weight"],
                "threshold": threshold,
                **metrics
            })

    results = pd.DataFrame(experiments)

    results = results.sort_values(
        by="f1_score",
        ascending=False
    )

    results.to_csv(
        EXPERIMENT_DIR / "experiment_results.csv",
        index=False
    )

    print("\n========== EXPERIMENT RESULTS ==========")
    print(results.to_string(index=False))

    return results


# ==========================================
# 7. Run experiment engine
# ==========================================

# ==========================================
# 8. Validate best experiment
# ==========================================

def validate_best_experiment():

    (
        X_train,
        X_validation,
        X_test,
        y_train,
        y_validation,
        y_test
    ) = load_experiment_data()

    # Select the best experiment using validation F1
    results = run_experiments()
    best = results.iloc[0]

    best_class_weight = (
        "balanced"
        if best["experiment"] == "Balanced Class Weight"
        else None
    )

    best_threshold = float(best["threshold"])

    # Train selected candidate
    candidate = create_candidate_model(best_class_weight)
    candidate.fit(X_train, y_train)

    candidate_metrics = evaluate_candidate(
        candidate, X_test, y_test, best_threshold
    )

    # Train original configuration on the same training data
    baseline = create_candidate_model()
    baseline.fit(X_train, y_train)

    baseline_metrics = evaluate_candidate(
        baseline, X_test, y_test, 0.5
    )

    # Save candidate separately
    joblib.dump(
        candidate,
        EXPERIMENT_DIR / "best_candidate_model.pkl"
    )

    candidate_config = {
        "model_path": str(EXPERIMENT_DIR / "best_candidate_model.pkl"),
        "threshold": best_threshold,
        "selected_experiment": str(best["experiment"]),
        "validation_f1": float(best["f1_score"]),
        "test_metrics": candidate_metrics,
        "status": "candidate_pending_approval"
    }

    with open(
        EXPERIMENT_DIR / "candidate_config.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(candidate_config, file, indent=4)


    report = {
        "selected_experiment": str(best["experiment"]),
        "selected_threshold": best_threshold,
        "baseline_test_metrics": baseline_metrics,
        "candidate_test_metrics": candidate_metrics,
        "f1_improved": (
            candidate_metrics["f1_score"]
            > baseline_metrics["f1_score"]
        )
    }

    with open(
        EXPERIMENT_DIR / "validation_report.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=4)

    print("\n========== FINAL CANDIDATE VALIDATION ==========")
    print(json.dumps(report, indent=4))

    return report
if __name__ == "__main__":
    validate_best_experiment()