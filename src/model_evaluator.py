
import joblib
import pandas as pd

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ==========================================
# 1. Define evaluation function
# ==========================================

def evaluate_classification_model(
    model,
    evaluation_data,
    target_column
):

    # Separate input features and actual labels

    X = evaluation_data.drop(
        columns=[target_column]
    )

    y_actual = evaluation_data[target_column]


    # Generate predictions

    y_predicted = model.predict(X)


    # Calculate evaluation metrics

    metrics = {

        "accuracy": float(
            accuracy_score(y_actual, y_predicted)
        ),

        "precision": float(
            precision_score(
                y_actual,
                y_predicted,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_actual,
                y_predicted,
                zero_division=0
            )
        ),

        "f1_score": float(
            f1_score(
                y_actual,
                y_predicted,
                zero_division=0
            )
        )
    }


    # Generate confusion matrix

    matrix = confusion_matrix(
        y_actual,
        y_predicted
    )


    # Generate classification report

    detailed_report = classification_report(
        y_actual,
        y_predicted,
        output_dict=True,
        zero_division=0
    )


    # Prepare evaluation result

    evaluation_result = {

        "evaluation_status": "completed",

        "problem_type": "binary_classification",

        "total_samples": int(len(evaluation_data)),

        "metrics": metrics,

        "confusion_matrix": matrix.tolist(),

        "classification_report": detailed_report
    }


    return evaluation_result
