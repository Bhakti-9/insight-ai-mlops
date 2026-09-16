import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# ==========================================
# 1. Load dataset
# ==========================================

df = pd.read_csv("data/customer_churn.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# ==========================================
# 2. Separate features and target
# ==========================================

X = df.drop("churn", axis=1)
y = df["churn"]


# ==========================================
# 3. Define feature types
# ==========================================

numeric_features = [
    "age",
    "monthly_charges",
    "tenure",
    "support_calls"
]

categorical_features = [
    "contract"
]


# ==========================================
# 4. Numeric preprocessing
# ==========================================

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


# ==========================================
# 5. Categorical preprocessing
# ==========================================

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])


# ==========================================
# 6. Complete preprocessor
# ==========================================

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])


# ==========================================
# 7. Train/Test split
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# ==========================================
# 8. Define models
# ==========================================

logistic_model = LogisticRegression(
    max_iter=1000
)

random_forest_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

xgb_model = XGBClassifier(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.05,
    random_state=42,
    eval_metric="logloss"
)


models = {
    "Logistic Regression": logistic_model,
    "Random Forest": random_forest_model,
    "XGBoost": xgb_model
}


# ==========================================
# 9. Train and evaluate models
# ==========================================

results = []

for model_name, model in models.items():

    print("\n" + "=" * 50)
    print(f"Training: {model_name}")
    print("=" * 50)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")

    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })


# ==========================================
# 10. Create comparison table
# ==========================================

results_df = pd.DataFrame(results)

print("\n")
print("=" * 70)
print("MODEL COMPARISON")
print("=" * 70)

print(results_df)


# ==========================================
# 11. Find best model
# ==========================================

best_model_row = results_df.loc[
    results_df["F1 Score"].idxmax()
]

best_model_name = best_model_row["Model"]

print("\nBest Model:")
print(best_model_row)


# ==========================================
# 12. Save comparison results
# ==========================================

results_df.to_csv(
    "models/model_comparison.csv",
    index=False
)


# ==========================================
# 13. Train best model again
# ==========================================

best_model = models[best_model_name]

best_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", best_model)
])

best_pipeline.fit(X_train, y_train)


# ==========================================
# 14. Save best model
# ==========================================

joblib.dump(
    best_pipeline,
    "models/best_model.pkl"
)

print(
    f"\nBest model '{best_model_name}' "
    "saved successfully!"
)