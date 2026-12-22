# InsightAI — System Architecture
## 1. Overview
InsightAI is an intelligent MLOps platform that combines machine learning monitoring, data drift detection, model diagnostics, explainability, recommendations, and experimentation.
The application follows this workflow:
**Monitor → Detect → Diagnose → Recommend → Experiment → Validate → Improve**
## 2. High-Level Architecture
```mermaid
flowchart TD
    U[User] --> D[Streamlit Dashboard]
    D --> API[FastAPI Backend]
    API --> MP[Model Performance Monitoring]
    API --> DD[Data Drift Detection]
    API --> CM[Custom Model Evaluation]
    API --> CD[Custom Drift Detection]
    MP --> DG[Model Diagnostics]
    DD --> DG
    DG --> RC[Root Cause Analysis]
    RC --> SH[SHAP Explainability]
    RC --> RE[Recommendation Engine]
    RE --> EE[Experiment Engine]
    EE --> VA[Candidate Model Validation]
    VA --> MM[Model Promotion / Rollback]
    API --> ML[MLflow Experiment Tracking]
    API --> MR[Model and Report Files]
```
## 3. Technology Stack
| Layer | Technology | Responsibility |
|---|---|---|
| Frontend | Streamlit | Interactive monitoring dashboard |
| Backend | FastAPI | REST API and request handling |
| Machine Learning | Scikit-learn, XGBoost | Model training and evaluation |
| Data Processing | Pandas, NumPy | Dataset processing and analysis |
| Explainability | SHAP | Feature contribution analysis |
| Experiment Tracking | MLflow | Experiment tracking |
| Testing | Pytest | Automated testing |
| CI | GitHub Actions | Automated test execution |
| Deployment | Docker, Docker Compose | Containerized application deployment |
## 4. Main Components
### Dashboard — `dashboard.py`
Provides the user interface for:
- Model performance monitoring
- Data drift analysis
- Root cause analysis
- AI-powered recommendations
- Model experiments and optimization
- Churn prediction
- Custom model evaluation
### API — `src/api.py`
The FastAPI backend connects the dashboard to the platform's services.
It handles requests, uploaded files, model evaluation, drift detection, and other application operations.
### Model Evaluation — `src/model_evaluator.py`
Evaluates classification models using metrics such as:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
### Model Monitoring — `src/monitor_performance.py`
Monitors model performance and generates performance reports.
### Drift Detection — `src/detect_drift.py`
Compares reference and incoming datasets to identify statistically significant feature distribution changes.
### Custom Model Evaluation — `src/custom_model_service.py`
Evaluates uploaded trained machine learning models using user-provided evaluation datasets.
### Custom Drift Detection — `src/custom_drift_service.py`
Analyzes uploaded reference and incoming CSV datasets and identifies feature-level drift.
### Diagnostics and Root Cause Analysis
The diagnostic modules investigate prediction errors and potentially contributing features.
Relevant modules:
- `src/model_diagnostics.py`
- `src/feature_error_analysis.py`
- `src/root_cause_analysis.py`
### Explainability — `src/explainability.py`
Uses SHAP to explain feature contributions to model predictions.
### Recommendation Engine — `src/recommendation_engine.py`
Generates actionable model improvement suggestions based on diagnostic findings.
### Experiment Engine — `src/experiment_engine.py`
Supports alternative model configurations, candidate evaluation, validation, promotion, and rollback workflows.
## 5. Core Application Workflow
1. **Monitor:** Evaluate model performance using classification metrics.
2. **Detect:** Compare reference and incoming data distributions.
3. **Diagnose:** Investigate errors and affected features.
4. **Explain:** Use feature contribution analysis to understand predictions.
5. **Recommend:** Generate possible model improvement actions.
6. **Experiment:** Evaluate alternative configurations.
7. **Validate:** Compare candidate performance with the baseline.
8. **Improve:** Promote an approved candidate or retain/restore the previous model.
## 6. Custom Evaluation Workflows
### Custom Model Evaluation
Endpoint:
`POST /custom-model/evaluate`
Inputs:
- Trained model file (`.pkl` or `.joblib`)
- Evaluation dataset (`.csv`)
- Target column
- Positive class label
The API evaluates the uploaded model and returns performance metrics and analysis results.
### Custom Data Drift Detection
Endpoint:
`POST /custom-model/drift`
Inputs:
- Reference dataset (`.csv`)
- Incoming dataset (`.csv`)
- Optional ignored columns
The service compares feature distributions and returns drift analysis results.
## 7. Deployment Architecture
The application runs as two Docker Compose services:
```mermaid
flowchart TD
    U[User's Browser]
    U -->|Port 8502| S[Streamlit Container]
    U -->|Port 8000| F[FastAPI Container]
    S -->|HTTP API Requests| F
    F --> M[ML and Monitoring Services]
    M --> R[Models and Reports]
    M --> L[MLflow Tracking]
```
Local access:
- Streamlit Dashboard: `http://localhost:8502`
- FastAPI Documentation: `http://localhost:8000/docs`
## 8. Automated Testing and Continuous Integration
InsightAI uses Pytest for automated testing.
The test suite covers:
- Model evaluation
- Custom model evaluation service
- Custom drift detection service
- FastAPI custom upload endpoints
GitHub Actions runs the automated test suite on pushes and pull requests targeting the `main` branch.
Workflow file:
`.github/workflows/tests.yml`
## 9. Project Scope and Limitations
- The primary demonstration use case is binary customer churn classification.
- Custom model evaluation supports compatible uploaded model files and evaluation datasets.
- Custom drift detection compares uploaded reference and incoming datasets.
- Statistical drift indicates distribution changes; it does not automatically prove model performance degradation.
- Model recommendations are suggestions and should be validated through experiments before deployment.
## 10. Future Enhancements
Potential future improvements include:
- Persistent database-backed monitoring history
- Cloud deployment
- Scheduled monitoring and alerts
- Additional model types and evaluation metrics
- Integration with production model serving systems
---
**InsightAI — Monitor, Diagnose, Explain, and Improve Machine Learning Models.**
