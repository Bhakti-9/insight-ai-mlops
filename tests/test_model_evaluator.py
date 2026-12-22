
import pandas as pd
import pytest

from src.model_evaluator import evaluate_classification_model


# A simple model that returns predefined predictions
class FixedPredictionModel:

    def __init__(self, predictions):
        self.predictions = predictions

    def predict(self, X):
        return self.predictions


@pytest.fixture
def evaluation_data():
    return pd.DataFrame({
        "age": [20, 30, 40, 50],
        "churn": [0, 0, 1, 1]
    })


# Test 1: Check whether evaluation completes successfully
def test_evaluation_status(evaluation_data):

    model = FixedPredictionModel([0, 1, 0, 1])

    result = evaluate_classification_model(
        model,
        evaluation_data,
        "churn"
    )

    assert result["evaluation_status"] == "completed"


# Test 2: Check total number of evaluated samples
def test_total_samples(evaluation_data):

    model = FixedPredictionModel([0, 1, 0, 1])

    result = evaluate_classification_model(
        model,
        evaluation_data,
        "churn"
    )

    assert result["total_samples"] == 4


# Test 3: Check performance metrics
def test_performance_metrics(evaluation_data):

    model = FixedPredictionModel([0, 1, 0, 1])

    result = evaluate_classification_model(
        model,
        evaluation_data,
        "churn"
    )

    metrics = result["metrics"]

    assert metrics["accuracy"] == pytest.approx(0.5)
    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["f1_score"] == pytest.approx(0.5)


# Test 4: Check confusion matrix
def test_confusion_matrix(evaluation_data):

    model = FixedPredictionModel([0, 1, 0, 1])

    result = evaluate_classification_model(
        model,
        evaluation_data,
        "churn"
    )

    assert result["confusion_matrix"] == [
        [1, 1],
        [1, 1]
    ]


# Test 5: Check classification report
def test_classification_report(evaluation_data):

    model = FixedPredictionModel([0, 1, 0, 1])

    result = evaluate_classification_model(
        model,
        evaluation_data,
        "churn"
    )

    report = result["classification_report"]

    assert "0" in report
    assert "1" in report
    assert "accuracy" in report


# Test 6: Check behavior when target column is missing
def test_missing_target_column(evaluation_data):

    model = FixedPredictionModel([0, 1, 0, 1])

    data_without_target = evaluation_data.drop(
        columns=["churn"]
    )

    with pytest.raises(KeyError):
        evaluate_classification_model(
            model,
            data_without_target,
            "churn"
        )
