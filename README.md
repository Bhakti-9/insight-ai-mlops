# InsightAI â€” AI-Powered Intelligent MLOps Assistant

InsightAI is an AI-powered MLOps platform designed to monitor machine learning models, detect data drift, investigate model performance issues, identify potential root causes, and recommend model improvements.

Unlike traditional model monitoring dashboards, InsightAI focuses on helping users understand **why a model may be underperforming and what actions can be taken to improve it.**

It follows an intelligent model improvement workflow:

**Monitor â†’ Detect â†’ Diagnose â†’ Recommend â†’ Experiment â†’ Validate â†’ Improve**

The project currently demonstrates its capabilities using a customer churn prediction model.

## Key Features

- **Model Performance Monitoring:** Evaluate model performance using accuracy, precision, recall, F1-score, and confusion matrix.
- **Data Drift Detection:** Identify statistical changes in incoming data compared with reference data.
- **Custom Data Drift Detection:** Upload reference and incoming CSV datasets to identify feature-level distribution changes.
- **Root Cause Analysis:** Investigate prediction errors, affected features, and potential factors contributing to performance issues.
- **Model Explainability:** Use SHAP to understand feature contributions to model predictions.
- **AI-Powered Recommendations:** Generate actionable suggestions based on monitoring and diagnostic findings.
- **Automated Experimentation:** Test alternative model configurations and decision thresholds.
- **Candidate Model Validation:** Compare candidate models against baseline performance using validation metrics.
- **Model Promotion and Rollback:** Apply approval and performance criteria before promoting a candidate model, with rollback support.
- **Custom Model Evaluation:** Evaluate supported trained machine learning models using uploaded datasets and generate performance reports.
- **REST API:** Access platform functionality through FastAPI endpoints.
- **Interactive Dashboard:** Explore monitoring, diagnostics, recommendations, experiments, and custom evaluations through Streamlit.
- **Docker Support:** Run the API and dashboard using Docker Compose.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn, XGBoost |
| Data Processing | Pandas, NumPy |
| Model Explainability | SHAP |
| Experiment Tracking | MLflow |
| Backend | FastAPI |
| Frontend | Streamlit |
| Containerization | Docker, Docker Compose |
| Testing | Pytest |

## Project Architecture

```text
InsightAI/
â”œâ”€â”€ data/
â”‚   â””â”€â”€ customer_churn.csv
â”‚
â”œâ”€â”€ models/
â”‚   â”œâ”€â”€ experiments/
â”‚   â”œâ”€â”€ active_model.pkl
â”‚   â”œâ”€â”€ churn_baseline_model.pkl
â”‚   â”œâ”€â”€ baseline_report.json
â”‚   â”œâ”€â”€ drift_report.json
â”‚   â”œâ”€â”€ performance_report.json
â”‚   â”œâ”€â”€ diagnostic_report.json
â”‚   â””â”€â”€ root_cause_report.json
â”‚
â”œâ”€â”€ src/
â”‚   â”œâ”€â”€ api.py
â”‚   â”œâ”€â”€ train_model.py
â”‚   â”œâ”€â”€ detect_drift.py
â”‚   â”œâ”€â”€ custom_drift_service.py
â”‚   â”œâ”€â”€ custom_model_service.py
â”‚   â”œâ”€â”€ model_evaluator.py
â”‚   â”œâ”€â”€ model_diagnostics.py
â”‚   â”œâ”€â”€ feature_error_analysis.py
â”‚   â”œâ”€â”€ monitor_performance.py
â”‚   â”œâ”€â”€ root_cause_analysis.py
â”‚   â”œâ”€â”€ explainability.py
â”‚   â”œâ”€â”€ recommendation_engine.py
â”‚   â””â”€â”€ experiment_engine.py
â”‚
â”œâ”€â”€ tests/
â”‚   â””â”€â”€ test_model_evaluator.py
â”‚
â”œâ”€â”€ dashboard.py
â”œâ”€â”€ Dockerfile
â”œâ”€â”€ docker-compose.yml
â”œâ”€â”€ requirements.txt
â”œâ”€â”€ .gitignore
â””â”€â”€ README.md
```

## How InsightAI Works

1. **Monitor:** Evaluate model performance using classification metrics.
2. **Detect:** Identify statistical changes in reference and incoming datasets.
3. **Diagnose:** Analyze prediction errors and investigate potential contributing factors.
4. **Recommend:** Generate suggestions for improving model performance.
5. **Experiment:** Evaluate alternative model configurations and thresholds.
6. **Validate:** Compare candidate models against baseline performance.
7. **Improve:** Promote an approved candidate model or roll back when necessary.

## Running Locally

### 1. Clone the repository

```bash
git clone https://github.com/Bhakti-9/insight-ai-mlops.git
cd insight-ai-mlops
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

Check running containers:

```bash
docker compose ps
```

Stop the services:

```bash
docker compose down
```

## Running Tests

Run the automated test suite using Pytest:

```bash
python -m pytest -v
```

## Current Scope

InsightAI currently demonstrates an integrated MLOps workflow using a binary classification customer churn prediction use case. It also supports custom model evaluation and custom dataset drift analysis through uploaded CSV files.

The platform combines model monitoring, explainability, diagnostics, recommendations, experimentation, and model management into a unified application.

## Project Goal

The goal of InsightAI is to move beyond traditional model monitoring by helping users understand **why a model is underperforming and what can be done to improve it.**

InsightAI aims to make model monitoring, diagnosis, experimentation, and continuous model improvement part of one integrated workflow.

## Continuous Integration

InsightAI uses GitHub Actions to automatically run the Pytest suite whenever code is pushed to the `main` branch or a pull request targets `main`.
Workflow configuration:
`.github/workflows/tests.yml`
The automated test suite currently contains 35 tests covering model evaluation, custom model evaluation, drift detection, and API endpoints.

## Architecture Documentation

For detailed system architecture, component responsibilities, application workflows, API integration, and deployment design, see:
[System Architecture](docs/ARCHITECTURE.md)