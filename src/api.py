
import math
import subprocess
import sys
from src.recommendation_engine import generate_recommendations
from src.explainability import explain_prediction

from pathlib import Path
import json

import joblib
import pandas as pd
from pydantic import BaseModel, Field


from fastapi import FastAPI, HTTPException, UploadFile, File, Form
import io
import uuid
from src.custom_model_service import evaluate_custom_model
from src.custom_drift_service import detect_custom_data_drift

app = FastAPI(
    title="Insight AI - MLOps Assistant",
    description="API for model monitoring, drift detection, and root cause analysis.",
    version="1.0.0"
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "models"


def read_report(filename: str):
    file_path = REPORTS_DIR / filename

    if not file_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"{filename} not found. Generate the report first."
        )

    try:
        with open(file_path, "r", encoding="utf-8") as file:
            return json.load(file)
    except json.JSONDecodeError:
        raise HTTPException(
            status_code=500,
            detail=f"{filename} contains invalid JSON."
        )


@app.get("/")
def home():
    return {
        "project": "Insight AI",
        "message": "AI-Powered Intelligent MLOps Assistant API is running!",
        "docs": "/docs"
    }


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.get("/reports/baseline")
def get_baseline_report():
    return read_report("baseline_report.json")


@app.get("/reports/drift")
def get_drift_report():
    return read_report("drift_report.json")


@app.get("/reports/performance")
def get_performance_report():
    return read_report("performance_report.json")


@app.get("/reports/root-cause")
def get_root_cause_report():
    return read_report("root_cause_report.json")
@app.get("/recommendations")

def get_recommendations():

    drift_report = read_report("drift_report.json")
    performance_report = read_report("performance_report.json")
    diagnostic_report = read_report("diagnostic_report.json")
    feature_analysis = read_report("feature_analysis_report.json")

    recommendations = generate_recommendations(
        drift_report,
        performance_report,
        diagnostic_report,
        feature_analysis
    )

    return recommendations

EXPERIMENT_DIR = PROJECT_ROOT / "models" / "experiments"


@app.get("/experiments/results")
def get_experiment_results():
    path = EXPERIMENT_DIR / "experiment_results.csv"

    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="Experiment results not found."
        )

    results_df = pd.read_csv(path)

    # Convert NaN values into JSON-compatible None values
    results_df = results_df.astype(object).where(
        pd.notna(results_df),
        None
    )

    return results_df.to_dict(orient="records")



@app.get("/experiments/validation")
def get_experiment_validation():
    path = EXPERIMENT_DIR / "validation_report.json"

    if not path.exists():
        raise HTTPException(status_code=404, detail="Validation report not found.")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


@app.get("/experiments/candidate")
def get_candidate_config():
    path = EXPERIMENT_DIR / "candidate_config.json"

    if not path.exists():
        raise HTTPException(status_code=404, detail="Candidate configuration not found.")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


@app.get("/model/active")
def get_active_model():
    if ACTIVE_CONFIG_PATH.exists():
        with open(ACTIVE_CONFIG_PATH, "r", encoding="utf-8") as file:
            return json.load(file)

    return {
        "model_type": "baseline",
        "threshold": 0.5,
        "status": "active"
    }


MODEL_PATH = PROJECT_ROOT / "models" / "churn_baseline_model.pkl"

ACTIVE_MODEL_PATH = PROJECT_ROOT / "models" / "active_model.pkl"
ACTIVE_CONFIG_PATH = PROJECT_ROOT / "models" / "active_model_config.json"

# Start with the original baseline model.
model = joblib.load(MODEL_PATH)
ACTIVE_THRESHOLD = 0.5
ACTIVE_MODEL_TYPE = "baseline"

# Load the promoted model after an API restart, if one exists.
if ACTIVE_CONFIG_PATH.exists() and ACTIVE_MODEL_PATH.exists():
    with open(ACTIVE_CONFIG_PATH, "r", encoding="utf-8") as file:
        active_config = json.load(file)

    model = joblib.load(ACTIVE_MODEL_PATH)
    ACTIVE_THRESHOLD = float(active_config["threshold"])
    ACTIVE_MODEL_TYPE = active_config["model_type"]



class CustomerData(BaseModel):
    age: int = Field(ge=18, le=100)
    monthly_charges: float = Field(ge=0)
    tenure: int = Field(ge=0)
    support_calls: int = Field(ge=0)
    contract: str

class PromotionApproval(BaseModel):
    approved: bool



@app.post("/predict")
def predict_churn(customer: CustomerData):
    customer_df = pd.DataFrame([customer.model_dump()])

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(customer_df)[0]
        churn_probability = float(probabilities[1])
        prediction = int(churn_probability >= ACTIVE_THRESHOLD)
    else:
        prediction = int(model.predict(customer_df)[0])
        churn_probability = None

    result = {
        "model_type": ACTIVE_MODEL_TYPE,
        "prediction": prediction,
        "churn_status": (
            "Likely to churn" if prediction == 1
            else "Unlikely to churn"
        ),
        "decision_threshold": ACTIVE_THRESHOLD
    }

    if churn_probability is not None:
        result["churn_probability"] = round(churn_probability, 4)

    return result



@app.post("/predict-candidate")
def predict_candidate(customer: CustomerData):
    candidate_dir = (
        PROJECT_ROOT / "models" / "experiments"
    )

    config_path = candidate_dir / "candidate_config.json"
    model_path = candidate_dir / "best_candidate_model.pkl"

    if not config_path.exists() or not model_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Candidate model or configuration not found."
        )

    try:
        with open(config_path, "r", encoding="utf-8") as file:
            config = json.load(file)

        if config.get("status") != "candidate_pending_approval":
            raise HTTPException(
                status_code=400,
                detail="Candidate is not available for experimental predictions."
            )

        threshold = float(config["threshold"])

        if not 0 <= threshold <= 1:
            raise ValueError("Invalid candidate threshold.")

        candidate_model = joblib.load(model_path)

        customer_df = pd.DataFrame([customer.model_dump()])

        if not hasattr(candidate_model, "predict_proba"):
            raise ValueError("Candidate model does not support probability predictions.")

        probabilities = candidate_model.predict_proba(customer_df)[0]
        churn_probability = float(probabilities[1])

        prediction = int(churn_probability >= threshold)

        return {
            "model_type": "experimental_candidate",
            "prediction": prediction,
            "churn_status": (
                "Likely to churn" if prediction == 1
                else "Unlikely to churn"
            ),
            "churn_probability": round(churn_probability, 4),
            "decision_threshold": threshold,
            "approval_status": config["status"]
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Candidate prediction failed: {str(error)}"
        )



@app.post("/experiments/promote")
def promote_candidate(approval: PromotionApproval):
    global model, ACTIVE_THRESHOLD, ACTIVE_MODEL_TYPE

    if not approval.approved:
        return {
            "status": "promotion_cancelled",
            "message": "Candidate was not promoted."
        }

    experiment_dir = PROJECT_ROOT / "models" / "experiments"

    candidate_path = experiment_dir / "best_candidate_model.pkl"
    candidate_config_path = experiment_dir / "candidate_config.json"
    validation_path = experiment_dir / "validation_report.json"

    if not all([
        candidate_path.exists(),
        candidate_config_path.exists(),
        validation_path.exists()
    ]):
        raise HTTPException(
            status_code=404,
            detail="Candidate or validation files are missing."
        )

    with open(candidate_config_path, "r", encoding="utf-8") as file:
        candidate_config = json.load(file)

    with open(validation_path, "r", encoding="utf-8") as file:
        validation_report = json.load(file)

    if candidate_config.get("status") != "candidate_pending_approval":
        raise HTTPException(
            status_code=400,
            detail="Candidate is not awaiting approval."
        )

    # Configurable promotion policy
    MIN_PRECISION = 0.40
    MAX_PRECISION_DROP = 0.20

    baseline = validation_report.get("baseline_test_metrics", {})
    candidate = validation_report.get("candidate_test_metrics", {})

    required_metrics = ["precision", "recall", "f1_score"]

    if not all(
        metric in baseline and metric in candidate
        for metric in required_metrics
    ):
        raise HTTPException(
            status_code=400,
            detail="Required validation metrics are missing."
        )

    try:
        baseline_precision = float(baseline["precision"])
        baseline_recall = float(baseline["recall"])
        baseline_f1 = float(baseline["f1_score"])

        candidate_precision = float(candidate["precision"])
        candidate_recall = float(candidate["recall"])
        candidate_f1 = float(candidate["f1_score"])

        metrics = [
            baseline_precision,
            baseline_recall,
            baseline_f1,
            candidate_precision,
            candidate_recall,
            candidate_f1
        ]

        if not all(
            math.isfinite(value) and 0 <= value <= 1
            for value in metrics
        ):
            raise ValueError("Invalid validation metric values.")

    except (TypeError, ValueError) as error:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid validation metrics: {error}"
        )

    # Evaluate each promotion rule
    checks = {
        "f1_improved": candidate_f1 > baseline_f1,
        "minimum_precision_met": candidate_precision >= MIN_PRECISION,
        "precision_drop_within_limit": (
            candidate_precision >= baseline_precision - MAX_PRECISION_DROP
        ),
        "recall_not_reduced": candidate_recall >= baseline_recall
    }

    failed_checks = [
        name for name, passed in checks.items()
        if not passed
    ]

    if failed_checks:
        raise HTTPException(
            status_code=400,
            detail={
                "status": "promotion_blocked",
                "message": "Candidate failed promotion policy.",
                "checks": checks,
                "failed_checks": failed_checks,
                "baseline_metrics": baseline,
                "candidate_metrics": candidate
            }
        )

    try:
        candidate_model = joblib.load(candidate_path)
        threshold = float(candidate_config["threshold"])

        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("Invalid candidate threshold.")

        # Preserve baseline: never overwrite the original model.
        joblib.dump(candidate_model, ACTIVE_MODEL_PATH)

        active_config = {
            "model_type": "promoted_candidate",
            "threshold": threshold,
            "selected_experiment": candidate_config["selected_experiment"],
            "test_metrics": candidate,
            "status": "active"
        }

        with open(ACTIVE_CONFIG_PATH, "w", encoding="utf-8") as file:
            json.dump(active_config, file, indent=4)

        # Update the running API.
        model = candidate_model
        ACTIVE_THRESHOLD = threshold
        ACTIVE_MODEL_TYPE = "promoted_candidate"

        candidate_config["status"] = "promoted"

        with open(candidate_config_path, "w", encoding="utf-8") as file:
            json.dump(candidate_config, file, indent=4)

        return {
            "status": "promotion_successful",
            "message": "Candidate passed all promotion checks.",
            "active_model": ACTIVE_MODEL_TYPE,
            "decision_threshold": ACTIVE_THRESHOLD,
            "promotion_checks": checks,
            "baseline_preserved": True
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Model promotion failed: {str(error)}"
        )


@app.post("/model/rollback")
def rollback_model(approval: PromotionApproval):
    global model, ACTIVE_THRESHOLD, ACTIVE_MODEL_TYPE

    if not approval.approved:
        return {
            "status": "rollback_cancelled",
            "message": "Model rollback was not approved."
        }

    # Original baseline model is preserved separately.
    baseline_path = PROJECT_ROOT / "models" / "churn_baseline_model.pkl"

    if not baseline_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Original baseline model not found."
        )

    try:
        # Load the original baseline model.
        baseline_model = joblib.load(baseline_path)

        # Restore baseline as the active model.
        joblib.dump(baseline_model, ACTIVE_MODEL_PATH)

        active_config = {
            "model_type": "baseline",
            "threshold": 0.5,
            "status": "active",
            "rollback_reason": "Restored original baseline model"
        }

        with open(ACTIVE_CONFIG_PATH, "w", encoding="utf-8") as file:
            json.dump(active_config, file, indent=4)

        # Update the running API immediately.
        model = baseline_model
        ACTIVE_THRESHOLD = 0.5
        ACTIVE_MODEL_TYPE = "baseline"

        # Update candidate status if its configuration exists.
        candidate_config_path = (
            PROJECT_ROOT
            / "models"
            / "experiments"
            / "candidate_config.json"
        )

        if candidate_config_path.exists():
            with open(candidate_config_path, "r", encoding="utf-8") as file:
                candidate_config = json.load(file)

            if candidate_config.get("status") == "promoted":
                candidate_config["status"] = "rolled_back"

                with open(
                    candidate_config_path,
                    "w",
                    encoding="utf-8"
                ) as file:
                    json.dump(candidate_config, file, indent=4)

        return {
            "status": "rollback_successful",
            "message": "Original baseline model restored successfully.",
            "active_model": ACTIVE_MODEL_TYPE,
            "decision_threshold": ACTIVE_THRESHOLD,
            "restored_model": str(baseline_path)
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Model rollback failed: {str(error)}"
        )

@app.post("/explain")
def explain_customer(customer: CustomerData):
    try:
        explanation = explain_prediction(customer.model_dump())
        return explanation

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Could not generate explanation: {str(error)}"
        )

@app.post("/monitor/run")
def run_monitoring_api():
    script_path = PROJECT_ROOT / "src" / "run_monitoring.py"

    process = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=180,
    )

    if process.returncode != 0:
        raise HTTPException(
            status_code=500,
            detail={
                "message": "Monitoring workflow failed.",
                "output": process.stdout,
                "error": process.stderr,
            },
        )

    try:
        return json.loads(process.stdout)
    except json.JSONDecodeError:
        raise HTTPException(
            status_code=500,
            detail="Monitoring completed, but its output was not valid JSON.",
        )

# ---------- Custom Model Evaluation ----------

@app.post("/custom-model/evaluate")
async def evaluate_uploaded_model(
    model_file: UploadFile = File(...),
    dataset_file: UploadFile = File(...),
    target_column: str = Form(...),
    positive_label: str = Form(...)
):
    allowed_extensions = (".pkl", ".joblib")

    if not model_file.filename.lower().endswith(allowed_extensions):
        raise HTTPException(
            status_code=400,
            detail="Upload a .pkl or .joblib model file."
        )

    if not dataset_file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Upload a CSV evaluation dataset."
        )

    try:
        model_bytes = await model_file.read()
        dataset_bytes = await dataset_file.read()

        # Basic upload size limits: 50 MB per file.
        max_size = 50 * 1024 * 1024

        if len(model_bytes) > max_size or len(dataset_bytes) > max_size:
            raise HTTPException(
                status_code=413,
                detail="Each uploaded file must be 50 MB or smaller."
            )

        if not model_bytes or not dataset_bytes:
            raise HTTPException(
                status_code=400,
                detail="Uploaded files cannot be empty."
            )

        # Only load model files from trusted sources.
        uploaded_model = joblib.load(io.BytesIO(model_bytes))

        evaluation_data = pd.read_csv(io.BytesIO(dataset_bytes))

        if not isinstance(evaluation_data, pd.DataFrame):
            raise ValueError("Invalid evaluation dataset.")

        result = evaluate_custom_model(
            model=uploaded_model,
            evaluation_data=evaluation_data,
            target_column=target_column,
            positive_label=positive_label
        )

        result["model_filename"] = model_file.filename
        result["dataset_filename"] = dataset_file.filename

        return result

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=400,
            detail=f"Custom model evaluation failed: {str(error)}"
        )

    finally:
        await model_file.close()
        await dataset_file.close()


# ---------- Custom Data Drift Detection ----------

@app.post("/custom-model/drift")
async def detect_uploaded_data_drift(
    reference_file: UploadFile = File(...),
    incoming_file: UploadFile = File(...),
    ignored_columns: str = Form("")
):
    if not reference_file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Reference dataset must be a CSV file."
        )

    if not incoming_file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Incoming dataset must be a CSV file."
        )

    try:
        reference_bytes = await reference_file.read()
        incoming_bytes = await incoming_file.read()

        # Maximum upload size: 50 MB per file.
        max_size = 50 * 1024 * 1024

        if len(reference_bytes) > max_size or len(incoming_bytes) > max_size:
            raise HTTPException(
                status_code=413,
                detail="Each uploaded file must be 50 MB or smaller."
            )

        if not reference_bytes or not incoming_bytes:
            raise HTTPException(
                status_code=400,
                detail="Uploaded CSV files cannot be empty."
            )

        reference_data = pd.read_csv(
            io.BytesIO(reference_bytes)
        )

        incoming_data = pd.read_csv(
            io.BytesIO(incoming_bytes)
        )

        if reference_data.empty or incoming_data.empty:
            raise HTTPException(
                status_code=400,
                detail="Both datasets must contain rows."
            )

        ignored_column_list = [
            column.strip()
            for column in ignored_columns.split(",")
            if column.strip()
        ]

        result = detect_custom_data_drift(
            reference_data=reference_data,
            incoming_data=incoming_data,
            ignored_columns=ignored_column_list
        )

        result["reference_filename"] = reference_file.filename
        result["incoming_filename"] = incoming_file.filename

        return result

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=400,
            detail=f"Custom data drift detection failed: {str(error)}"
        )

    finally:
        await reference_file.close()
        await incoming_file.close()
