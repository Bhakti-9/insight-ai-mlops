
import joblib
import pandas as pd
import shap

from pathlib import Path
from sklearn.model_selection import train_test_split


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "churn_baseline_model.pkl"
DATA_PATH = PROJECT_ROOT / "data" / "customer_churn.csv"


def explain_prediction(customer_data):
    """
    Explain an individual churn prediction using SHAP.
    """

    # 1. Load the trained pipeline
    pipeline = joblib.load(MODEL_PATH)

    # 2. Load the original dataset
    df = pd.read_csv(DATA_PATH)

    X = df.drop("churn", axis=1)
    y = df["churn"]

    # 3. Recreate the original training split
    X_train, _, _, _ = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # 4. Separate preprocessing and Logistic Regression
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]

    # 5. Prepare background data
    background_data = X_train.sample(
        n=min(100, len(X_train)),
        random_state=42
    )

    background_transformed = preprocessor.transform(
        background_data
    )

    # 6. Transform the selected customer
    customer_df = pd.DataFrame([customer_data])

    customer_transformed = preprocessor.transform(
        customer_df
    )

    # 7. Create SHAP explainer
    explainer = shap.LinearExplainer(
        model,
        background_transformed
    )

    shap_values = explainer(customer_transformed)

    # 8. Get transformed feature names
    feature_names = preprocessor.get_feature_names_out()

    contributions = shap_values.values[0]

    # 9. Prepare feature explanations
    feature_explanations = []

    for feature, contribution in zip(
        feature_names,
        contributions
    ):
        feature_explanations.append({
            "feature": feature,
            "contribution": round(float(contribution), 6),
            "influence": (
                "Increases churn prediction"
                if contribution > 0
                else "Decreases churn prediction"
                if contribution < 0
                else "No significant contribution"
            )
        })

    # 10. Sort by absolute contribution
    feature_explanations.sort(
        key=lambda item: abs(item["contribution"]),
        reverse=True
    )

    # 11. Get prediction probability
    probability = model.predict_proba(
        customer_transformed
    )[0][1]

    return {
        "churn_probability": round(float(probability), 4),
        "base_value": round(
            float(shap_values.base_values[0]), 6
        ),
        "explanations": feature_explanations,
        "explanation_scale": "Log-odds"
    }
