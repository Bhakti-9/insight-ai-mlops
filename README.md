# Insight AI — Intelligent MLOps Monitoring & Optimization Platform

Insight AI is an AI-powered MLOps platform designed to monitor machine learning models, identify performance issues, analyze their potential root causes, and recommend model improvements.

It follows an intelligent model improvement workflow:

**Diagnose → Recommend → Experiment → Improve → Validate**

The project currently uses a customer churn prediction model as its demonstration use case.

## Key Features

- **Model Monitoring:** Evaluate model performance using accuracy, precision, recall, and F1-score.
- **Data Drift Detection:** Identify changes in incoming data compared with baseline data.
- **Root Cause Analysis:** Investigate prediction errors and potential factors contributing to poor model performance.
- **Model Explainability:** Use SHAP to understand feature contributions to predictions.
- **AI Recommendations:** Generate actionable suggestions based on monitoring and diagnostic results.
- **Automated Experimentation:** Test alternative model configurations and decision thresholds.
- **Candidate Validation:** Compare candidate models against the baseline using validation and test metrics.
- **Model Promotion:** Apply approval and performance criteria before promoting a candidate.
- **Model Rollback:** Restore the original baseline model when needed.
- **REST API:** Access model predictions and platform functionality through FastAPI.
- **Interactive Dashboard:** Explore monitoring, diagnostics, recommendations, and experiments through Streamlit.
- **Docker Deployment:** Run the API and dashboard using Docker Compose.

## Technology Stack

- Python
- Scikit-learn
- Pandas and NumPy
- SHAP
- MLflow
- FastAPI
- Streamlit
- Docker and Docker Compose

## Project Architecture

```text
Insight-AI/
├── data/
│   └── customer_churn.csv
├── models/
│   ├── experiments/
│   ├── active_model.pkl
│   ├── churn_baseline_model.pkl
│   ├── baseline_report.json
│   ├── drift_report.json
│   ├── performance_report.json
│   ├── diagnostic_report.json
│   └── root_cause_report.json
├── src/
│   ├── api.py
│   ├── detect_drift.py
│   ├── experiment_engine.py
│   ├── explainability.py
│   ├── feature_error_analysis.py
│   ├── model_diagnostics.py
│   ├── model_evaluator.py
│   ├── monitor_performance.py
│   ├── recommendation_engine.py
│   ├── root_cause_analysis.py
│   ├── train_model.py
│   └── ...
├── dashboard.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## Running Locally

### 1. Clone the repository

```bash
git clone https://github.com/Bhakti-9/insight-ai-mlops.git
cd ai-mlops-assistant
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
```

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Start the FastAPI backend

```bash
uvicorn src.api:app --reload
```

API documentation:

http://localhost:8000/docs

### 5. Start the Streamlit dashboard

Open another terminal, activate the virtual environment, and run:

```bash
streamlit run dashboard.py
```

Dashboard:

http://localhost:8501

## Running with Docker

Make sure Docker Desktop is running.

Build and start both services:

```bash
docker compose up --build -d
```

Access the application:

- **Streamlit Dashboard:** http://localhost:8502
- **FastAPI Documentation:** http://localhost:8000/docs

Stop the services:

```bash
docker compose down
```

## Current Scope

The current implementation demonstrates binary classification model evaluation and optimization using a scikit-learn customer churn model.

The architecture is intended to evolve toward model registration and evaluation for externally supplied models and datasets, with support for additional model types and ML frameworks.

## Project Goal

The goal of Insight AI is to move beyond traditional model monitoring by helping users understand **why a model is underperforming and what can be done to improve it**.

Insight AI aims to make model monitoring, diagnosis, experimentation, and optimization part of one integrated workflow.