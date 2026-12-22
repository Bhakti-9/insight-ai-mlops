import io
import joblib
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.dummy import DummyClassifier
from src.api import app
client = TestClient(app)
def create_model_file():
    X = pd.DataFrame({
        "age": [20, 30, 40, 50],
        "monthly_charges": [100, 200, 300, 400]
    })
    y = ["no", "yes", "no", "yes"]
    model = DummyClassifier(strategy="constant", constant="yes")
    model.fit(X, y)
    buffer = io.BytesIO()
    joblib.dump(model, buffer)
    buffer.seek(0)
    return buffer.getvalue()
def test_custom_model_evaluation_success():
    model_bytes = create_model_file()
    dataset = pd.DataFrame({
        "age": [25, 35, 45, 55],
        "monthly_charges": [150, 250, 350, 450],
        "churn": ["no", "yes", "no", "yes"]
    })
    csv_bytes = dataset.to_csv(index=False).encode("utf-8")
    response = client.post(
        "/custom-model/evaluate",
        files={
            "model_file": ("model.pkl", model_bytes, "application/octet-stream"),
            "dataset_file": ("evaluation.csv", csv_bytes, "text/csv")
        },
        data={
            "target_column": "churn",
            "positive_label": "yes"
        }
    )
    assert response.status_code == 200
    result = response.json()
    assert result["evaluation_status"] == "completed"
    assert result["model_filename"] == "model.pkl"
    assert result["dataset_filename"] == "evaluation.csv"
def test_custom_model_rejects_invalid_model_extension():
    response = client.post(
        "/custom-model/evaluate",
        files={
            "model_file": ("model.txt", b"invalid", "text/plain"),
            "dataset_file": ("evaluation.csv", b"age,churn\n25,yes", "text/csv")
        },
        data={
            "target_column": "churn",
            "positive_label": "yes"
        }
    )
    assert response.status_code == 400
    assert "Upload a .pkl or .joblib" in response.json()["detail"]
def test_custom_drift_detection_success():
    reference = pd.DataFrame({
        "age": list(range(20, 40)),
        "monthly_charges": list(range(100, 120))
    })
    incoming = pd.DataFrame({
        "age": list(range(100, 120)),
        "monthly_charges": list(range(300, 320))
    })
    reference_bytes = reference.to_csv(index=False).encode("utf-8")
    incoming_bytes = incoming.to_csv(index=False).encode("utf-8")
    response = client.post(
        "/custom-model/drift",
        files={
            "reference_file": ("reference.csv", reference_bytes, "text/csv"),
            "incoming_file": ("incoming.csv", incoming_bytes, "text/csv")
        }
    )
    assert response.status_code == 200
    result = response.json()
    assert "reference_filename" in result
    assert "incoming_filename" in result
    assert result["reference_filename"] == "reference.csv"
    assert result["incoming_filename"] == "incoming.csv"
def test_custom_drift_rejects_invalid_file_extension():
    response = client.post(
        "/custom-model/drift",
        files={
            "reference_file": ("reference.txt", b"age\n20", "text/plain"),
            "incoming_file": ("incoming.csv", b"age\n30", "text/csv")
        }
    )
    assert response.status_code == 400
    assert "Reference dataset must be a CSV file" in response.json()["detail"]


def test_custom_model_rejects_empty_upload():
    dataset = b"age,churn\n25,yes\n35,no\n"

    response = client.post(
        "/custom-model/evaluate",
        files={
            "model_file": ("model.pkl", b"", "application/octet-stream"),
            "dataset_file": ("evaluation.csv", dataset, "text/csv")
        },
        data={
            "target_column": "churn",
            "positive_label": "yes"
        }
    )

    assert response.status_code == 400
    assert "cannot be empty" in response.json()["detail"]


def test_custom_model_rejects_missing_target_column():
    model_bytes = create_model_file()

    dataset = pd.DataFrame({
        "age": [25, 35, 45, 55],
        "monthly_charges": [150, 250, 350, 450],
        "actual_churn": ["no", "yes", "no", "yes"]
    })

    csv_bytes = dataset.to_csv(index=False).encode("utf-8")

    response = client.post(
        "/custom-model/evaluate",
        files={
            "model_file": ("model.pkl", model_bytes, "application/octet-stream"),
            "dataset_file": ("evaluation.csv", csv_bytes, "text/csv")
        },
        data={
            "target_column": "churn",
            "positive_label": "yes"
        }
    )

    assert response.status_code == 400
    assert "failed" in response.json()["detail"].lower()


def test_custom_drift_rejects_empty_upload():
    reference = b"age,charges\n20,100\n30,200\n"

    response = client.post(
        "/custom-model/drift",
        files={
            "reference_file": ("reference.csv", reference, "text/csv"),
            "incoming_file": ("incoming.csv", b"", "text/csv")
        }
    )

    assert response.status_code == 400
    assert "cannot be empty" in response.json()["detail"]
