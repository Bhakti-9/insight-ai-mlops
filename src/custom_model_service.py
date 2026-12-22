import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
def evaluate_custom_model(model, evaluation_data, target_column, positive_label):
    # Validate the uploaded dataset.
    if evaluation_data.empty:
        raise ValueError("The evaluation CSV is empty.")
    if target_column not in evaluation_data.columns:
        raise ValueError("The selected target column does not exist.")
    if evaluation_data[target_column].isnull().any():
        raise ValueError("The target column contains missing values.")
    if len(evaluation_data.columns) < 2:
        raise ValueError("The CSV must contain features and a target column.")
    X = evaluation_data.drop(columns=[target_column])
    y_actual = evaluation_data[target_column]
    if X.empty or X.isnull().all().any():
        raise ValueError("The dataset contains an empty feature column.")
    # Check feature compatibility when the model stores feature names.
    expected_features = getattr(model, "feature_names_in_", None)
    if expected_features is not None:
        expected_features = list(expected_features)
        if set(expected_features) != set(X.columns):
            missing = sorted(set(expected_features) - set(X.columns))
            extra = sorted(set(X.columns) - set(expected_features))
            raise ValueError(
                f"Feature mismatch. Missing columns: {missing}. "
                f"Unexpected columns: {extra}."
            )
        X = X[expected_features]
    # Validate binary classification labels.
    actual_classes = list(pd.unique(y_actual))
    if len(actual_classes) != 2:
        raise ValueError(
            "This version supports binary classification only. "
            "The target must contain exactly two classes."
        )
    class_lookup = {str(label): label for label in actual_classes}
    if str(positive_label) not in class_lookup:
        raise ValueError(
            f"Positive label '{positive_label}' is not present "
            f"in the target column. Available labels: {list(class_lookup)}"
        )
    positive_value = class_lookup[str(positive_label)]
    negative_value = next(
        label for label in actual_classes if label != positive_value
    )
    # Generate predictions.
    if not callable(getattr(model, "predict", None)):
        raise ValueError("The uploaded model does not support predict().")
    y_predicted = model.predict(X)
    y_predicted = pd.Series(y_predicted, index=y_actual.index)
    if not set(y_predicted.map(str).unique()).issubset(
        {str(positive_value), str(negative_value)}
    ):
        raise ValueError("The model returned labels outside the target classes.")
    # Calculate classification metrics.
    accuracy = accuracy_score(y_actual, y_predicted)
    precision = precision_score(
        y_actual, y_predicted, pos_label=positive_value, zero_division=0
    )
    recall = recall_score(
        y_actual, y_predicted, pos_label=positive_value, zero_division=0
    )
    f1 = f1_score(
        y_actual, y_predicted, pos_label=positive_value, zero_division=0
    )
    matrix = confusion_matrix(
        y_actual,
        y_predicted,
        labels=[negative_value, positive_value],
    )
    tn, fp, fn, tp = matrix.ravel()
    # Identify prediction error categories.
    error_types = []
    for actual, predicted in zip(y_actual, y_predicted):
        if actual == positive_value and predicted == negative_value:
            error_types.append("False Negative")
        elif actual == negative_value and predicted == positive_value:
            error_types.append("False Positive")
        else:
            error_types.append("Correct Prediction")
    # General numeric feature analysis.
    feature_analysis = []
    analysis_data = X.copy()
    analysis_data["prediction_result"] = error_types
    for column in X.select_dtypes(include="number").columns:
        group_means = analysis_data.groupby(
            "prediction_result"
        )[column].mean()
        feature_analysis.append({
            "feature": str(column),
            "mean_by_prediction_result": {
                str(key): float(value)
                for key, value in group_means.items()
            }
        })
    # Generate general recommendations from observed metrics.
    recommendations = []
    if recall < 0.60:
        recommendations.append({
            "priority": "High",
            "issue": "Low recall",
            "recommendation": (
                "Review missed positive cases, class imbalance, "
                "and the model decision threshold."
            )
        })
    if precision < 0.60:
        recommendations.append({
            "priority": "High",
            "issue": "Low precision",
            "recommendation": (
                "Investigate false positives and evaluate "
                "whether a different decision threshold improves precision."
            )
        })
    if f1 < 0.60:
        recommendations.append({
            "priority": "Medium",
            "issue": "Low F1 score",
            "recommendation": (
                "Compare alternative model configurations using "
                "a separate validation dataset."
            )
        })
    if fn > 0:
        recommendations.append({
            "priority": "Medium",
            "issue": "False negatives detected",
            "recommendation": (
                f"Investigate the {int(fn)} positive cases "
                "that the model incorrectly classified as negative."
            )
        })
    if fp > 0:
        recommendations.append({
            "priority": "Medium",
            "issue": "False positives detected",
            "recommendation": (
                f"Investigate the {int(fp)} negative cases "
                "that the model incorrectly classified as positive."
            )
        })
    if not recommendations:
        recommendations.append({
            "priority": "Info",
            "issue": "No major metric warning",
            "recommendation": (
                "Continue monitoring performance on representative "
                "unseen data."
            )
        })
    return {
        "evaluation_status": "completed",
        "problem_type": "binary_classification",
        "total_samples": int(len(evaluation_data)),
        "target_column": target_column,
        "positive_label": str(positive_value),
        "negative_label": str(negative_value),
        "metrics": {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
        },
        "confusion_matrix": {
            "labels": [str(negative_value), str(positive_value)],
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp),
            "matrix": matrix.tolist(),
        },
        "classification_report": classification_report(
            y_actual,
            y_predicted,
            output_dict=True,
            zero_division=0,
        ),
        "feature_error_analysis": feature_analysis,
        "recommendations": recommendations,
        "limitations": [
            "Binary classification only.",
            "Feature analysis currently covers numeric columns only.",
            "Recommendations are rule-based, not proof of root causes.",
            "Evaluation results depend on the quality and representativeness "
            "of the supplied evaluation dataset.",
        ],
    }
