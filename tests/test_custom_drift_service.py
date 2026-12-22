
import pandas as pd
import pytest

from src.custom_drift_service import detect_custom_data_drift


# Test 1: Identical distributions should show no drift.
def test_no_drift():
    reference = pd.DataFrame({
        "age": [20, 30, 40, 50, 60],
        "contract": ["Monthly", "Yearly", "Monthly", "Yearly", "Monthly"]
    })

    incoming = reference.copy()

    result = detect_custom_data_drift(reference, incoming)

    assert result["status"] == "completed"
    assert result["drift_detected"] is False
    assert result["drifted_features"] == []


# Test 2: Changed numerical values should detect drift.
def test_numerical_drift():
    reference = pd.DataFrame({
        "monthly_charges": list(range(100))
    })

    incoming = pd.DataFrame({
        "monthly_charges": list(range(1000, 1100))
    })

    result = detect_custom_data_drift(reference, incoming)

    assert result["drift_detected"] is True
    assert "monthly_charges" in result["drifted_features"]
    assert result["results"][0]["type"] == "numerical"
    assert result["results"][0]["test"] == "Kolmogorov-Smirnov"


# Test 3: Changed categorical values should detect drift.
def test_categorical_drift():
    reference = pd.DataFrame({
        "contract": ["Monthly"] * 90 + ["Yearly"] * 10
    })

    incoming = pd.DataFrame({
        "contract": ["Monthly"] * 10 + ["Yearly"] * 90
    })

    result = detect_custom_data_drift(reference, incoming)

    assert result["drift_detected"] is True
    assert "contract" in result["drifted_features"]
    assert result["results"][0]["type"] == "categorical"
    assert result["results"][0]["test"] == "Chi-square"


# Test 4: Ignored columns should not be analyzed.
def test_ignored_columns():
    reference = pd.DataFrame({
        "age": [20, 30, 40, 50],
        "customer_id": [1, 2, 3, 4]
    })

    incoming = pd.DataFrame({
        "age": [20, 30, 40, 50],
        "customer_id": [100, 200, 300, 400]
    })

    result = detect_custom_data_drift(
        reference,
        incoming,
        ignored_columns=["customer_id"]
    )

    assert result["features_analyzed"] == 1
    assert result["results"][0]["feature"] == "age"
    assert "customer_id" not in result["drifted_features"]


# Test 5: Empty datasets should raise an error.
def test_empty_dataset():
    reference = pd.DataFrame()
    incoming = pd.DataFrame({"age": [20, 30]})

    with pytest.raises(ValueError, match="Both datasets must contain rows"):
        detect_custom_data_drift(reference, incoming)


# Test 6: Different feature columns should raise an error.
def test_feature_mismatch():
    reference = pd.DataFrame({
        "age": [20, 30, 40],
        "salary": [1000, 2000, 3000]
    })

    incoming = pd.DataFrame({
        "age": [20, 30, 40],
        "monthly_charges": [100, 200, 300]
    })

    with pytest.raises(ValueError, match="Feature mismatch"):
        detect_custom_data_drift(reference, incoming)


# Test 7: Insufficient numerical values should skip analysis.
def test_insufficient_numerical_values():
    reference = pd.DataFrame({
        "age": [20]
    })

    incoming = pd.DataFrame({
        "age": [30]
    })

    result = detect_custom_data_drift(reference, incoming)

    assert result["features_analyzed"] == 0
    assert result["drift_detected"] is False


# Test 8: A single categorical value should skip analysis.
def test_single_category():
    reference = pd.DataFrame({
        "contract": ["Monthly"] * 5
    })

    incoming = pd.DataFrame({
        "contract": ["Monthly"] * 5
    })

    result = detect_custom_data_drift(reference, incoming)

    assert result["features_analyzed"] == 0
    assert result["drift_detected"] is False
