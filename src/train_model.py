import pandas as pd
import joblib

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
    f1_score,
    classification_report,
    confusion_matrix
)


# ---------------------------------------
# 1. Load dataset
# ---------------------------------------

df = pd.read_csv("data/customer_churn.csv")


# ---------------------------------------
# 2. Separate features and target
# ---------------------------------------

X = df.drop("churn", axis=1)
y = df["churn"]


# ---------------------------------------
# 3. Define feature types
# ---------------------------------------

numeric_features = [
    "age",
    "monthly_charges",
    "tenure",
    "support_calls"
]

categorical_features = [
    "contract"
]


# ---------------------------------------
# 4. Numeric preprocessing
# ---------------------------------------

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


# ---------------------------------------
# 5. Categorical preprocessing
# ---------------------------------------

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])


# ---------------------------------------
# 6. Combine preprocessing
# ---------------------------------------

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])


# ---------------------------------------
# 7. Train/test split
# ---------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# ---------------------------------------
# 8. Create model
# ---------------------------------------

model = LogisticRegression(max_iter=1000)


# ---------------------------------------
# 9. Create complete pipeline
# ---------------------------------------

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", model)
])


# ---------------------------------------
# 10. Train
# ---------------------------------------

print("Training model...")

pipeline.fit(X_train, y_train)


# ---------------------------------------
# 11. Predictions
# ---------------------------------------

y_pred = pipeline.predict(X_test)


# ---------------------------------------
# 12. Evaluation
# ---------------------------------------

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)


print("\n==============================")
print("MODEL PERFORMANCE")
print("==============================")

print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")


print("\nClassification Report:")
print(classification_report(y_test, y_pred))


print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# ---------------------------------------
# 13. Save model
# ---------------------------------------

joblib.dump(
    pipeline,
    "models/churn_baseline_model.pkl"
)

print("\nModel saved successfully!")