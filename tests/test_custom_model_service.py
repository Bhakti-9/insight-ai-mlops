
import pandas as pd
import pytest

from src.custom_model_service import evaluate_custom_model


# A simple fake model for testing.
class FakeModel:
    def __init__(self, predictions, feature_names=None):
        self.predictions = predictions

        if feature_names is not None:
            self.feature_names_in_ = feature_names

    def predict(self, X):
        return self.predictions


# Sample evaluation dataset.
def get_sample_data():
    return pd.DataFrame({
        "age": [20, 30, 40, 50],
        "monthly_charges": [100, 200, 300, 400],
        "churn": [0, 0, 1, 1]
    })


# Test 1: Successful model evaluation.
def test_custom_model_evaluation_success():
    data = get_sample_data()

    model = FakeModel([0, 1, 1, 0])

    result = evaluate_custom_model(
        model, data, "churn", 1
    )

    assert result["evaluation_status"] == "completed"
    assert result["problem_type"] == "binary_classification"
    assert result["total_samples"] == 4


# Test 2: Correct performance metrics.
def test_custom_model_performance_metrics():
    data = get_sample_data()

    model = FakeModel([0, 1, 1, 0])

    result = evaluate_custom_model(
        model, data, "churn", 1
    )

    metrics = result["metrics"]

    assert metrics["accuracy"] == pytest.approx(0.5)
    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["f1_score"] == pytest.approx(0.5)


# Test 3: Correct confusion matrix.
def test_custom_model_confusion_matrix():
    data = get_sample_data()

    model = FakeModel([0, 1, 1, 0])

    result = evaluate_custom_model(
        model, data, "churn", 1
    )

    matrix = result["confusion_matrix"]

    assert matrix["true_negatives"] == 1
    assert matrix["false_positives"] == 1
    assert matrix["false_negatives"] == 1
    assert matrix["true_positives"] == 1


# Test 4: Empty dataset should raise an error.
def test_empty_dataset():
    data = pd.DataFrame()

    model = FakeModel([])

    with pytest.raises(ValueError, match="evaluation CSV is empty"):
        evaluate_custom_model(model, data, "churn", 1)


# Test 5: Missing target column should raise an error.
def test_missing_target_column():
    data = pd.DataFrame({
        "age": [20, 30],
        "monthly_charges": [100, 200]
    })

    model = FakeModel([0, 1])

    with pytest.raises(ValueError, match="target column does not exist"):
        evaluate_custom_model(model, data, "churn", 1)


# Test 6: Missing target values should raise an error.
def test_missing_target_values():
    data = get_sample_data()
    data.loc[0, "churn"] = None

    model = FakeModel([0, 1, 1, 0])

    with pytest.raises(ValueError, match="target column contains missing values"):
        evaluate_custom_model(model, data, "churn", 1)


# Test 7: Only one target class should raise an error.
def test_single_target_class():
    data = get_sample_data()
    data["churn"] = [0, 0, 0, 0]

    model = FakeModel([0, 0, 0, 0])

    with pytest.raises(ValueError, match="exactly two classes"):
        evaluate_custom_model(model, data, "churn", 1)


# Test 8: Invalid positive label should raise an error.
def test_invalid_positive_label():
    data = get_sample_data()

    model = FakeModel([0, 1, 1, 0])

    with pytest.raises(ValueError, match="is not present"):
        evaluate_custom_model(model, data, "churn", 2)


# Test 9: Incorrect model features should raise an error.
def test_feature_mismatch():
    data = get_sample_data()

    model = FakeModel(
        [0, 1, 1, 0],
        feature_names=["age", "tenure"]
    )

    with pytest.raises(ValueError, match="Feature mismatch"):
        evaluate_custom_model(model, data, "churn", 1)


# Test 10: Model without predict() should raise an error.
def test_model_without_predict():
    data = get_sample_data()

    class InvalidModel:
        pass

    with pytest.raises(ValueError, match="does not support predict"):
        evaluate_custom_model(
            InvalidModel(), data, "churn", 1
        )


# Test 11: Model returning an invalid class should raise an error.
def test_invalid_prediction_labels():
    data = get_sample_data()

    model = FakeModel([0, 1, 2, 0])

    with pytest.raises(ValueError, match="labels outside the target classes"):
        evaluate_custom_model(model, data, "churn", 1)


# Test 12: An entirely empty feature column should raise an error.
def test_empty_feature_column():
    data = get_sample_data()
    data["age"] = None

    model = FakeModel([0, 1, 1, 0])

    with pytest.raises(ValueError, match="empty feature column"):
        evaluate_custom_model(model, data, "churn", 1)


# Test 13: Numeric feature error analysis should be generated.
def test_feature_error_analysis():
    data = get_sample_data()

    model = FakeModel([0, 1, 1, 0])

    result = evaluate_custom_model(model, data, "churn", 1)

    analysis = result["feature_error_analysis"]

    assert len(analysis) == 2
    assert analysis[0]["feature"] == "age"
    assert analysis[1]["feature"] == "monthly_charges"


# Test 14: Recommendations should be generated for poor metrics.
def test_recommendations_for_poor_metrics():
    data = get_sample_data()

    model = FakeModel([0, 1, 1, 0])

    result = evaluate_custom_model(model, data, "churn", 1)

    issues = [
        item["issue"]
        for item in result["recommendations"]
    ]

    assert "Low recall" in issues
    assert "Low precision" in issues
    assert "Low F1 score" in issues
    assert "False negatives detected" in issues
    assert "False positives detected" in issues
