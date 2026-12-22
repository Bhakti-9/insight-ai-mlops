

import requests
import streamlit as st
import pandas as pd

import os

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="Insight AI | MLOps Platform",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Styling ----------
st.markdown("""
<style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    .hero {
        padding: 1.5rem;
        border-radius: 16px;
        background: linear-gradient(120deg, #10213b, #174c65);
        color: white;
        margin-bottom: 1.5rem;
    }
    .hero h1 {
        color: white;
        margin-bottom: 0.25rem;
    }
    .hero p {
        color: #d7e8f2;
        margin-bottom: 0;
    }
    div[data-testid="stMetric"] {
        background: rgba(128, 128, 128, 0.08);
        padding: 16px;
        border-radius: 12px;
        border: 1px solid rgba(128, 128, 128, 0.18);
    }
</style>
""", unsafe_allow_html=True)


# ---------- API helpers ----------
def get_report(endpoint):
    try:
        response = requests.get(
            f"{API_URL}{endpoint}", timeout=10
        )
        response.raise_for_status()
        return response.json()
    except requests.RequestException as error:
        st.error(f"Could not fetch {endpoint}: {error}")
        return None


def show_metrics(report):
    if not report:
        return

    metrics = report.get("best_model", report)
    keys = [
        ("accuracy", "Accuracy"),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1_score", "F1 Score"),
    ]

    available = [
        (key, label)
        for key, label in keys
        if isinstance(metrics.get(key), (int, float))
    ]

    if not available:
        st.json(report)
        return

    columns = st.columns(len(available))
    for column, (key, label) in zip(columns, available):
        column.metric(label, f"{metrics[key]:.2%}")


# ---------- Header ----------
st.markdown("""
<div class="hero">
    <h1>🤖 Insight AI</h1>
    <p>AI-Powered Intelligent MLOps Assistant</p>
    <p>Model monitoring · Data drift · Root cause analysis · Predictions</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.title("Insight AI")
    st.caption("MLOps Control Center")
    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Model Performance",
            "Data Drift",
            "Root Cause Analysis",
            "AI Recommendations",
            "Experiments & Model Optimization",
            "Churn Prediction",
            "Custom Model Evaluation",
        ],
    )
    st.divider()
    st.caption("Backend: FastAPI")
    st.caption("Frontend: Streamlit")
    st.caption("Model: Logistic Regression")

# ---------- Overview ----------
if page == "Overview":
    st.header("🏠 Platform Overview")
    st.write(
        "Your central monitoring hub for model performance, "
        "data drift, and customer churn predictions."
    )

    # Fetch reports
    baseline = get_report("/reports/baseline")
    performance = get_report("/reports/performance")
    drift = get_report("/reports/drift")

    # System status
    st.subheader("⚙️ System Status")

    try:
        health_response = requests.get(
            f"{API_URL}/health", timeout=5
        )
        api_online = health_response.ok
    except requests.RequestException:
        api_online = False

    status_col1, status_col2, status_col3 = st.columns(3)

    with status_col1:
        if api_online:
            st.success("🟢 API Connected")
        else:
            st.error("🔴 API Unavailable")

    with status_col2:
        if baseline:
            st.success("🟢 Baseline Report Available")
        else:
            st.warning("🟡 Baseline Report Unavailable")

    with status_col3:
        if performance and drift:
            st.success("🟢 Monitoring Reports Available")
        else:
            st.warning("🟡 Some Reports Unavailable")

    st.divider()

    # Key monitoring metrics
    st.subheader("📊 Key Monitoring Metrics")

    baseline_f1 = None
    current_f1 = None

    if baseline:
        best_model = baseline.get("best_model", {})
        baseline_f1 = best_model.get("f1_score")

    if performance:
        baseline_f1 = performance.get(
            "baseline_f1_score", baseline_f1
        )
        current_f1 = performance.get("current_f1_score")

    drifted = drift.get("drifted_features", []) if drift else []

    metric1, metric2, metric3, metric4 = st.columns(4)

    with metric1:
        st.metric(
            "Baseline F1 Score",
            f"{baseline_f1:.2%}"
            if isinstance(baseline_f1, (int, float))
            else "N/A"
        )

    with metric2:
        st.metric(
            "Current F1 Score",
            f"{current_f1:.2%}"
            if isinstance(current_f1, (int, float))
            else "N/A"
        )

    with metric3:
        st.metric("Drifted Features", len(drifted))

    with metric4:
        if performance:
            status = (
                "Degraded"
                if performance.get("performance_degraded") is True
                else "No Degradation Flagged"
                if performance.get("performance_degraded") is False
                else "Unavailable"
            )
        else:
            status = "Unavailable"

        st.metric("Performance Status", status)

    st.divider()

    # Baseline model information
    if baseline:
        st.subheader("🤖 Baseline Model")

        best_model = baseline.get("best_model", {})

        st.markdown(
            f"**Selected model:** "
            f"{best_model.get('name', 'N/A')}"
        )

        show_metrics(baseline)

    # Monitoring status
    st.subheader("🔎 Monitoring Summary")

    summary_col1, summary_col2 = st.columns(2)

    with summary_col1:
        st.markdown("**Model Performance**")

        if performance:
            if performance.get("performance_degraded") is True:
                st.error(
                    "The configured rule flagged performance degradation."
                )
            elif performance.get("performance_degraded") is False:
                st.success(
                    "The configured rule did not flag degradation."
                )
            else:
                st.info("Performance status is unavailable.")
        else:
            st.warning("Could not load the performance report.")

    with summary_col2:
        st.markdown("**Data Drift**")

        if drift:
            if drifted:
                st.warning(
                    f"Drift detected in {len(drifted)} feature(s)."
                )
                st.write(", ".join(drifted))
            else:
                st.success("No drifted features reported.")
        else:
            st.warning("Could not load the drift report.")

    # Quick insights
    st.subheader("💡 Quick Insights")

    if drifted:
        st.markdown(
            f"- **Features to investigate:** "
            f"{', '.join(drifted)}."
        )
    else:
        st.markdown("- No drifted features are currently reported.")

    if (
        isinstance(baseline_f1, (int, float))
        and isinstance(current_f1, (int, float))
    ):
        difference = current_f1 - baseline_f1

        st.markdown(
            f"- **F1 score difference:** {difference:+.2%} "
            "compared with the baseline."
        )

    st.info(
        "Demo limitation: drift detection uses simulated incoming data, "
        "and performance evaluation uses held-out validation data. "
        "These reports do not establish live production model health."
    )

    # Run monitoring
    st.divider()
    st.subheader("🚀 Run Automated Monitoring")

    st.write(
        "Run data drift detection, model performance evaluation, "
        "and root cause analysis."
    )

    if st.button(
        "▶ Run Monitoring Workflow",
        type="primary",
        disabled=not api_online
    ):
        with st.spinner("Running monitoring workflow..."):
            try:
                response = requests.post(
                    f"{API_URL}/monitor/run",
                    timeout=180
                )
                response.raise_for_status()
                result = response.json()

                if result.get("status") == "success":
                    st.success(
                        "Monitoring workflow completed successfully!"
                    )
                    st.json(result)

                    st.info(
                        "Refresh the page to load the updated reports."
                    )
                else:
                    st.error(
                        "The workflow returned an unexpected result."
                    )
                    st.json(result)

            except requests.RequestException as error:
                st.error(f"Monitoring workflow failed: {error}")

# ---------- Model Performance ----------
elif page == "Model Performance":
    st.header("📊 Model Performance")

    baseline = get_report("/reports/baseline")
    performance = get_report("/reports/performance")

    if baseline:
        st.subheader("Baseline Metrics")
        show_metrics(baseline)

    if performance:
        st.subheader("Current Evaluation")
        show_metrics(performance)

        current = performance.get("current_metrics", {})
        metric_names = [
            key for key in
            ["accuracy", "precision", "recall", "f1_score"]
            if isinstance(current.get(key), (int, float))
        ]

        if metric_names:
            chart_data = pd.DataFrame({
                "Metric": metric_names,
                "Score": [current[key] for key in metric_names],
            }).set_index("Metric")
            st.bar_chart(chart_data, y="Score")

        with st.expander("View full performance report"):
            st.json(performance)

        st.caption(
            "These metrics are from held-out test-set validation, "
            "not newly labeled production data."
        )

# ---------- Data Drift ----------
elif page == "Data Drift":
    st.header("🔍 Feature Drift Analysis")
    st.write(
        "Compare incoming feature distributions with the reference data "
        "to identify statistically significant changes."
    )

    drift = get_report("/reports/drift")

    if drift:
        results = drift.get("results", [])
        drifted = drift.get("drifted_features", [])

        # Summary metrics
        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Reference Rows",
            f"{drift.get('reference_rows', 0):,}"
        )
        col2.metric(
            "Incoming Rows",
            f"{drift.get('incoming_rows', 0):,}"
        )
        col3.metric(
            "Features Checked",
            len(results)
        )
        col4.metric(
            "Drifted Features",
            len(drifted)
        )

        st.divider()

        # Overall status
        if drift.get("drift_detected", False):
            st.warning(
                "Statistical drift was detected in "
                f"{len(drifted)} feature(s)."
            )
        else:
            st.success("No feature drift was detected.")

        if drift.get("simulation_used", False):
            st.info(
                "Demonstration mode: the incoming data was simulated. "
                "These results do not establish real production drift."
            )

        # Feature-level results
        st.subheader("Feature-Level Results")

        if results:
            table_data = []

            for item in results:
                p_value = item.get("p_value")
                is_drifted = item.get("drift_detected", False)

                table_data.append({
                    "Feature": item.get("feature", "Unknown"),
                    "Type": item.get("type", "Unknown").title(),
                    "Statistical Test": item.get("test", "Unknown"),
                    "P-value": (
                        f"{p_value:.3e}"
                        if isinstance(p_value, (int, float))
                        else "N/A"
                    ),
                    "Drift Status": (
                        "Drift detected" if is_drifted
                        else "No drift"
                    ),
                })

            st.dataframe(
                pd.DataFrame(table_data),
                width="stretch",
                hide_index=True,
            )

            # P-value visualization
            st.subheader("Statistical Significance")

            chart_data = pd.DataFrame([
                {
                    "Feature": item.get("feature", "Unknown"),
                    "P-value": max(
                        float(item["p_value"]), 1e-300
                    ),
                }
                for item in results
                if isinstance(item.get("p_value"), (int, float))
            ])

            if not chart_data.empty:
                chart_data = chart_data.set_index("Feature")
                st.bar_chart(chart_data, y="P-value")

            st.caption(
                "The configured significance threshold is "
                f"{drift.get('p_value_threshold', 0.05)}. "
                "Smaller p-values indicate stronger evidence against "
                "the test's null hypothesis; they do not measure "
                "the size or business impact of drift."
            )

        # Features requiring attention
        st.subheader("Features Requiring Attention")

        if drifted:
            for feature in drifted:
                st.markdown(f"- ⚠️ **{feature.replace('_', ' ').title()}**")
        else:
            st.write("No features are currently flagged.")

        with st.expander("View raw drift report"):
            st.json(drift)

# ---------- Root Cause Analysis ----------
elif page == "Root Cause Analysis":
    st.header("🧠 Root Cause Analysis")
    st.write(
        "Understand the detected data changes, review possible causes, "
        "and identify recommended actions."
    )

    root_cause = get_report("/reports/root-cause")

    if root_cause:
        # Model performance metrics
        st.subheader("Model Performance Overview")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Baseline F1 Score",
            f"{root_cause.get('baseline_f1_score', 0):.2%}"
        )

        col2.metric(
            "Current F1 Score",
            f"{root_cause.get('current_f1_score', 0):.2%}"
        )

        if root_cause.get("performance_degraded", False):
            col3.metric("Performance Status", "Degraded")
            st.warning("The configured rule detected performance degradation.")
        else:
            col3.metric("Performance Status", "Stable")
            st.success(
                "The configured performance rule did not flag degradation."
            )

        st.divider()

        # Detected features
        st.subheader("🔍 Features with Detected Drift")

        drifted_features = root_cause.get("drifted_features", [])

        if drifted_features:
            cols = st.columns(min(len(drifted_features), 3))

            for i, feature in enumerate(drifted_features):
                with cols[i % len(cols)]:
                    st.info(feature.replace("_", " ").title())
        else:
            st.success("No drifted features were reported.")

        # Key findings
        st.subheader("📋 Key Findings")

        findings = root_cause.get("findings", [])

        if findings:
            for finding in findings:
                st.markdown(f"- {finding}")
        else:
            st.write("No findings are available.")

        # Possible causes
        st.subheader("🕵️ Possible Causes")

        possible_causes = root_cause.get("possible_causes", [])

        if possible_causes:
            for i, cause in enumerate(possible_causes, start=1):
                with st.container(border=True):
                    st.markdown(f"**Possible Cause {i}**")
                    st.write(cause)
        else:
            st.write("No possible causes were reported.")

        # Recommendations
        st.subheader("✅ Recommended Actions")

        recommendations = root_cause.get("recommendations", [])

        if recommendations:
            for recommendation in recommendations:
                st.markdown(f"- {recommendation}")
        else:
            st.write("No recommendations are available.")

        # Important limitations
        st.divider()
        st.subheader("⚠️ Interpretation and Limitations")
        st.info(root_cause.get(
            "note",
            "Possible causes are hypotheses and should be investigated "
            "before drawing conclusions."
        ))

        with st.expander("View Raw Root Cause Report"):
            st.json(root_cause)

    else:
        st.error(
            "Could not load the root cause report. "
            "Check that the FastAPI server is running and the report exists."
        )


# ---------- AI Recommendations ----------
elif page == "AI Recommendations":
    st.header("🧠 AI-Powered Recommendations")

    st.write(
        "Review monitoring issues and get prioritised "
        "actions to improve model reliability."
    )

    if st.button("🔄 Refresh Recommendations"):
        st.rerun()

    try:
        response = requests.get(
            f"{API_URL}/recommendations",
            timeout=10
        )
        response.raise_for_status()

        data = response.json()

        recommendations = data.get("recommendations", [])

        st.subheader("📊 Recommendation Summary")

        st.metric(
            "Total Recommendations",
            data.get("total_recommendations", len(recommendations))
        )

        st.divider()

        if recommendations:
            st.subheader("Recommended Actions")

            for i, item in enumerate(recommendations, start=1):

                priority = item.get("priority", "INFO")

                if priority == "HIGH":
                    color = "🔴"
                elif priority == "MEDIUM":
                    color = "🟠"
                elif priority == "LOW":
                    color = "🟢"
                else:
                    color = "🔵"

                with st.container(border=True):
                    st.markdown(
                        f"### {color} {item.get('issue', 'Unknown Issue')}"
                    )

                    st.caption(f"Priority: {priority}")

                    st.markdown("**Why this matters**")
                    st.write(item.get("reason", "No reason provided."))

                    st.markdown("**Recommended action**")
                    st.write(item.get("action", "No action provided."))

        else:
            st.success("No recommendations are currently available.")

    except requests.RequestException as error:
        st.error(f"Could not load recommendations: {error}")


# ---------- Experiments & Model Optimization ----------
elif page == "Experiments & Model Optimization":

    st.header("Experiments & Model Optimization")

    st.write(
        "Compare experimental configurations, validate candidate models, "
        "and control model promotion."
    )

    # Fetch experiment information
    results = get_report("/experiments/results")
    validation = get_report("/experiments/validation")
    candidate = get_report("/experiments/candidate")
    active = get_report("/model/active")

    st.subheader("Active Model")

    if active:
        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Active Model",
            active.get("model_type", "Unknown")
        )

        col2.metric(
            "Decision Threshold",
            f"{active.get('threshold', 0.5):.2f}"
        )

        col3.metric(
            "Status",
            active.get("status", "Unknown").replace("_", " ").title()
        )
        st.divider()

        st.subheader("Model Recovery")

        st.write(
            "Restore the original baseline model if the active "
            "model needs to be reverted."
        )

        if active.get("model_type") != "baseline":

            if st.button("Rollback to Baseline Model", type="secondary"):
                try:
                    response = requests.post(
                        f"{API_URL}/model/rollback",
                        json={"approved": True},
                        timeout=30
                    )

                    response.raise_for_status()

                    st.success("Baseline model restored successfully!")
                    st.json(response.json())
                    st.rerun()

                except requests.RequestException as error:
                    st.error(f"Rollback failed: {error}")

        else:
            st.success("Original baseline model is currently active.")


    # Experiment comparison
    st.subheader("Experiment Results")

    if results:
        results_df = pd.DataFrame(results)

        st.dataframe(
            results_df,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Configurations are ranked using validation F1 score."
        )
    else:
        st.warning("Experiment results are not available.")

    st.divider()

    # Baseline versus candidate validation
    st.subheader("Baseline vs Candidate Validation")

    if validation:
        baseline = validation.get("baseline_test_metrics", {})
        candidate_metrics = validation.get("candidate_test_metrics", {})

        metric_names = [
            "accuracy",
            "precision",
            "recall",
            "f1_score"
        ]

        comparison = pd.DataFrame({
            "Baseline": [
                baseline.get(metric, 0) for metric in metric_names
            ],
            "Candidate": [
                candidate_metrics.get(metric, 0) for metric in metric_names
            ]
        }, index=["Accuracy", "Precision", "Recall", "F1 Score"])

        st.bar_chart(comparison)

        col1, col2 = st.columns(2)

        col1.metric(
            "Baseline F1",
            f"{baseline.get('f1_score', 0):.2%}"
        )

        col2.metric(
            "Candidate F1",
            f"{candidate_metrics.get('f1_score', 0):.2%}",
            delta=(
                f"{candidate_metrics.get('f1_score', 0) - baseline.get('f1_score', 0):+.2%}"
            )
        )

        st.write(
            "**Selected experiment:**",
            validation.get("selected_experiment", "N/A")
        )

        st.write(
            "**Selected threshold:**",
            validation.get("selected_threshold", "N/A")
        )

        if validation.get("f1_improved"):
            st.success("Candidate achieved a higher test F1 score.")
        else:
            st.warning("Candidate did not improve test F1 score.")

        with st.expander("View complete validation report"):
            st.json(validation)

    else:
        st.warning("Candidate validation report is unavailable.")

    st.divider()


# ---------- Candidate Model Approval ----------
    st.subheader("Candidate Model Approval")

    if candidate and validation:

        status = candidate.get("status", "unknown")

        baseline = validation.get("baseline_test_metrics", {})
        candidate_metrics = validation.get("candidate_test_metrics", {})

        # Promotion policy (keep synchronized with src/api.py)
        MIN_PRECISION = 0.40
        MAX_PRECISION_DROP = 0.20

        required_metrics = ["precision", "recall", "f1_score"]

        if all(
            metric in baseline and metric in candidate_metrics
            for metric in required_metrics
        ):

            baseline_f1 = float(baseline["f1_score"])
            baseline_precision = float(baseline["precision"])
            baseline_recall = float(baseline["recall"])

            candidate_f1 = float(candidate_metrics["f1_score"])
            candidate_precision = float(candidate_metrics["precision"])
            candidate_recall = float(candidate_metrics["recall"])

            checks = {
                "F1 score improved": candidate_f1 > baseline_f1,
                "Minimum precision met": candidate_precision >= MIN_PRECISION,
                "Precision drop within limit": (
                    candidate_precision >= baseline_precision - MAX_PRECISION_DROP
                ),
                "Recall not reduced": candidate_recall >= baseline_recall
            }

            st.write("**Candidate status:**", status.replace("_", " ").title())
            st.write("**Selected threshold:**", candidate.get("threshold", "N/A"))

            st.divider()

            st.markdown("**Promotion Policy Evaluation**")

            for rule, passed in checks.items():
                if passed:
                    st.success(f"PASS — {rule}")
                else:
                    st.error(f"FAIL — {rule}")

            st.divider()

            st.markdown("**Baseline vs Candidate Metrics**")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Precision",
                f"{candidate_precision:.2%}",
                f"{candidate_precision - baseline_precision:+.2%}"
            )

            col2.metric(
                "Recall",
                f"{candidate_recall:.2%}",
                f"{candidate_recall - baseline_recall:+.2%}"
            )

            col3.metric(
                "F1 Score",
                f"{candidate_f1:.2%}",
                f"{candidate_f1 - baseline_f1:+.2%}"
            )

            all_passed = all(checks.values())

            if status == "promoted":
                st.success(
                    "This candidate has already been promoted and is currently "
                    "the active model."
                )

                if not all_passed:
                    st.warning(
                        "Under the current promotion policy, this candidate "
                        "would not qualify for a new promotion."
                    )

            elif status == "candidate_pending_approval":

                if all_passed:
                    st.success(
                        "Candidate passed all promotion checks and is eligible "
                        "for approval."
                    )

                    st.warning(
                        "Promotion will replace the active model. "
                        "The original baseline model will remain preserved."
                    )

                    if st.button(
                        "Approve & Promote Candidate",
                        type="primary"
                    ):
                        try:
                            response = requests.post(
                                f"{API_URL}/experiments/promote",
                                json={"approved": True},
                                timeout=30
                            )

                            response.raise_for_status()

                            st.success("Candidate promoted successfully!")
                            st.json(response.json())
                            st.rerun()

                        except requests.HTTPError as error:
                            try:
                                detail = error.response.json().get(
                                    "detail",
                                    "Promotion was rejected."
                                )
                            except Exception:
                                detail = str(error)

                            st.error("Promotion was blocked.")

                            if isinstance(detail, dict):
                                st.json(detail)
                            else:
                                st.write(detail)

                        except requests.RequestException as error:
                            st.error(f"API connection failed: {error}")

                else:
                    st.error(
                        "Promotion blocked: the candidate failed one or more "
                        "promotion policy checks."
                    )

                    st.write(
                        "Resolve the failed criteria before attempting promotion."
                    )

            else:
                st.info("No candidate is currently awaiting approval.")

        else:
            st.warning(
                "Required validation metrics are missing. "
                "Promotion eligibility cannot be evaluated."
            )

    else:
        st.warning("Candidate configuration or validation report is unavailable.")



# ---------- Churn Prediction ----------
elif page == "Churn Prediction":
    st.header("🔮 Customer Churn Prediction")
    st.write(
        "Enter customer details to predict churn and understand "
        "which factors influence the model's prediction."
    )

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input(
                "Age", min_value=18, max_value=100, value=35
            )
            monthly_charges = st.number_input(
                "Monthly Charges", min_value=0.0, value=85.5
            )
            tenure = st.number_input(
                "Tenure (months)", min_value=0, value=8
            )

        with col2:
            support_calls = st.number_input(
                "Support Calls", min_value=0, value=4
            )
            contract = st.selectbox(
                "Contract",
                ["Monthly", "One year", "Two year"],
            )

        submitted = st.form_submit_button(
            "Predict Churn", type="primary"
        )

    if submitted:
        customer = {
            "age": age,
            "monthly_charges": monthly_charges,
            "tenure": tenure,
            "support_calls": support_calls,
            "contract": contract,
        }

        try:
            # 1. Get churn prediction
            response = requests.post(
                f"{API_URL}/predict",
                json=customer,
                timeout=30,
            )
            response.raise_for_status()
            result = response.json()

            if result.get("prediction") == 1:
                st.warning(
                    result.get("churn_status", "Likely to churn")
                )
            else:
                st.success(
                    result.get("churn_status", "Unlikely to churn")
                )

            if "churn_probability" in result:
                st.metric(
                    "Estimated Churn Probability",
                    f"{result['churn_probability']:.2%}",
                )

            with st.expander("View prediction response"):
                st.json(result)

            # 2. Get SHAP explanation
            st.divider()
            st.subheader("🧠 Why did the model make this prediction?")
            st.write(
                "SHAP explains how each customer feature influences "
                "the model's churn prediction."
            )

            explanation_response = requests.post(
                f"{API_URL}/explain",
                json=customer,
                timeout=30,
            )
            explanation_response.raise_for_status()
            explanation_data = explanation_response.json()

            explanations = explanation_data.get(
                "explanations", []
            )

            if explanations:
                increasing = [
                    item for item in explanations
                    if item["contribution"] > 0
                ]

                decreasing = [
                    item for item in explanations
                    if item["contribution"] < 0
                ]

                st.markdown("#### 🔴 Factors increasing churn prediction")

                if increasing:
                    for item in increasing:
                        feature = item["feature"].split("__")[-1]

                        st.write(
                            f"**{feature.replace('_', ' ').title()}** "
                            f"— Contribution: "
                            f"{item['contribution']:.4f}"
                        )
                else:
                    st.info("No factors are increasing the prediction.")

                st.markdown("#### 🟢 Factors decreasing churn prediction")

                if decreasing:
                    for item in decreasing:
                        feature = item["feature"].split("__")[-1]

                        st.write(
                            f"**{feature.replace('_', ' ').title()}** "
                            f"— Contribution: "
                            f"{item['contribution']:.4f}"
                        )
                else:
                    st.info("No factors are decreasing the prediction.")

                st.caption(
                    "SHAP contributions are measured in log-odds, "
                    "not percentages. They explain the model's output "
                    "and do not prove real-world causes of churn."
                )

                with st.expander("View complete SHAP explanation"):
                    st.json(explanation_data)

        except requests.RequestException as error:
            st.error(f"Prediction or explanation request failed: {error}")

        except (KeyError, TypeError, ValueError) as error:
            st.error(f"Could not display the explanation: {error}")


# ---------- Custom Model Evaluation ----------

elif page == "Custom Model Evaluation":
    st.header("Custom Model Evaluation")

    st.write(
        "Upload your own trusted scikit-learn classification model "
        "and evaluation dataset to analyze its performance."
    )

    st.warning(
        "Only upload model files that you created and trust. "
        "Pickle/joblib files can execute code when loaded."
    )

    col1, col2 = st.columns(2)

    with col1:
        model_file = st.file_uploader(
            "Upload trained model",
            type=["pkl", "joblib"],
            key="custom_model_file"
        )

    with col2:
        dataset_file = st.file_uploader(
            "Upload evaluation CSV",
            type=["csv"],
            key="custom_dataset_file"
        )

    if dataset_file is not None:
        try:
            preview_data = pd.read_csv(dataset_file)

            st.subheader("Dataset Preview")
            st.write(f"Rows: {len(preview_data)}")
            st.dataframe(preview_data.head(5), use_container_width=True)

            target_column = st.selectbox(
                "Select target column",
                options=list(preview_data.columns),
                key="custom_target_column"
            )

            labels = list(
                preview_data[target_column].dropna().unique()
            )

            if len(labels) == 2:
                positive_label = st.selectbox(
                    "Select positive class",
                    options=labels,
                    key="custom_positive_label"
                )

                st.caption(
                    "The positive class is the outcome the model "
                    "should identify."
                )

                if st.button(
                    "Evaluate Custom Model",
                    type="primary",
                    disabled=model_file is None
                ):
                    with st.spinner("Evaluating your model..."):
                        try:
                            files = {
                                "model_file": (
                                    model_file.name,
                                    model_file.getvalue()
                                ),
                                "dataset_file": (
                                    dataset_file.name,
                                    dataset_file.getvalue()
                                )
                            }

                            form_data = {
                                "target_column": str(target_column),
                                "positive_label": str(positive_label)
                            }

                            response = requests.post(
                                f"{API_URL}/custom-model/evaluate",
                                files=files,
                                data=form_data,
                                timeout=180
                            )

                            response.raise_for_status()
                            result = response.json()

                            st.download_button(
    label="Download Evaluation Report (JSON)",
    data=__import__("json").dumps(result, indent=4),
    file_name="custom_model_evaluation_report.json",
    mime="application/json"
)

                            st.success("Model evaluation completed!")

                            st.subheader("Performance Metrics")

                            metrics = result["metrics"]
                            metric_columns = st.columns(4)

                            metric_columns[0].metric(
                                "Accuracy",
                                f"{metrics['accuracy']:.2%}"
                            )
                            metric_columns[1].metric(
                                "Precision",
                                f"{metrics['precision']:.2%}"
                            )
                            metric_columns[2].metric(
                                "Recall",
                                f"{metrics['recall']:.2%}"
                            )
                            metric_columns[3].metric(
                                "F1 Score",
                                f"{metrics['f1_score']:.2%}"
                            )

                            st.divider()

                            st.subheader("Confusion Matrix")

                            confusion = result["confusion_matrix"]

                            confusion_df = pd.DataFrame(
                                confusion["matrix"],
                                index=[
                                    f"Actual {label}"
                                    for label in confusion["labels"]
                                ],
                                columns=[
                                    f"Predicted {label}"
                                    for label in confusion["labels"]
                                ]
                            )

                            st.dataframe(confusion_df)

                            st.caption(
                                f"True Negatives: {confusion['true_negatives']} | "
                                f"False Positives: {confusion['false_positives']} | "
                                f"False Negatives: {confusion['false_negatives']} | "
                                f"True Positives: {confusion['true_positives']}"
                            )

                            st.divider()

                            st.subheader("AI Recommendations")

                            for recommendation in result["recommendations"]:
                                st.markdown(
                                    f"**{recommendation['priority']} Priority — "
                                    f"{recommendation['issue']}**"
                                )
                                st.write(recommendation["recommendation"])

                            st.divider()

                            st.subheader("Feature Error Analysis")

                            feature_analysis = result.get(
                                "feature_error_analysis", []
                            )

                            if feature_analysis:
                                st.dataframe(
                                    pd.DataFrame(feature_analysis),
                                    use_container_width=True
                                )
                            else:
                                st.info(
                                    "No numeric feature analysis available."
                                )

                            with st.expander("Classification Report"):
                                st.json(result["classification_report"])

                            with st.expander("Evaluation Details and Limitations"):
                                st.json({
                                    "samples": result["total_samples"],
                                    "target": result["target_column"],
                                    "positive_label": result["positive_label"],
                                    "model": result["model_filename"],
                                    "dataset": result["dataset_filename"],
                                    "limitations": result["limitations"]
                                })

                        except requests.RequestException as error:
                            st.error(f"Evaluation API request failed: {error}")
                            if error.response is not None:
                                st.error(error.response.text)

                        except (KeyError, ValueError, TypeError) as error:
                            st.error(f"Could not display evaluation: {error}")

            else:
                st.warning(
                    "The selected target column must contain exactly "
                    "two distinct classes for binary classification."
                )

        except Exception as error:
            st.error(f"Could not read the evaluation CSV: {error}")

    else:
        st.info(
            "Upload a CSV dataset to select its target column "
            "and configure the evaluation."
        )


    # ---------- Custom Data Drift Detection ----------

    st.divider()

    st.subheader("Custom Data Drift Detection")

    st.write(
        "Compare a reference dataset with an incoming dataset "
        "to identify changes in feature distributions."
    )

    drift_col1, drift_col2 = st.columns(2)

    with drift_col1:
        reference_file = st.file_uploader(
            "Upload Reference Dataset (CSV)",
            type=["csv"],
            key="custom_drift_reference"
        )

    with drift_col2:
        incoming_file = st.file_uploader(
            "Upload Incoming Dataset (CSV)",
            type=["csv"],
            key="custom_drift_incoming"
        )

    ignored_columns = st.text_input(
        "Columns to ignore (comma-separated)",
        value="churn",
        key="custom_drift_ignored_columns",
        help="Example: churn, customer_id"
    )

    if reference_file is not None and incoming_file is not None:

        try:
            reference_preview = pd.read_csv(reference_file)
            incoming_preview = pd.read_csv(incoming_file)

            preview_col1, preview_col2 = st.columns(2)

            with preview_col1:
                st.write("**Reference Dataset**")
                st.write(f"Rows: {len(reference_preview)}")
                st.dataframe(
                    reference_preview.head(5),
                    use_container_width=True
                )

            with preview_col2:
                st.write("**Incoming Dataset**")
                st.write(f"Rows: {len(incoming_preview)}")
                st.dataframe(
                    incoming_preview.head(5),
                    use_container_width=True
                )

            if st.button(
                "Detect Data Drift",
                type="primary",
                key="run_custom_drift"
            ):

                with st.spinner("Analyzing feature distributions..."):

                    drift_files = {
                        "reference_file": (
                            reference_file.name,
                            reference_file.getvalue(),
                            "text/csv"
                        ),
                        "incoming_file": (
                            incoming_file.name,
                            incoming_file.getvalue(),
                            "text/csv"
                        )
                    }

                    drift_form_data = {
                        "ignored_columns": ignored_columns
                    }

                    try:
                        drift_response = requests.post(
                            f"{API_URL}/custom-model/drift",
                            files=drift_files,
                            data=drift_form_data,
                            timeout=180
                        )

                        drift_response.raise_for_status()

                        drift_result = drift_response.json()

                        st.success("Data drift analysis completed!")

                        st.subheader("Drift Analysis Summary")

                        summary_col1, summary_col2, summary_col3 = (
                            st.columns(3)
                        )

                        summary_col1.metric(
                            "Reference Rows",
                            drift_result["reference_rows"]
                        )

                        summary_col2.metric(
                            "Incoming Rows",
                            drift_result["incoming_rows"]
                        )

                        summary_col3.metric(
                            "Features Analyzed",
                            drift_result["features_analyzed"]
                        )

                        if drift_result["drift_detected"]:
                            st.warning(
                                "Statistical data drift detected in "
                                f"{len(drift_result['drifted_features'])} "
                                "feature(s)."
                            )
                        else:
                            st.success(
                                "No statistically significant feature "
                                "drift detected."
                            )

                        st.subheader("Drifted Features")

                        if drift_result["drifted_features"]:
                            for feature in drift_result["drifted_features"]:
                                st.error(f"Drift detected: {feature}")
                        else:
                            st.info("No drifted features found.")

                        st.subheader("Feature-Level Analysis")

                        results_df = pd.DataFrame(
                            drift_result["results"]
                        )

                        if not results_df.empty:

                            results_df["status"] = results_df[
                                "drift_detected"
                            ].map({
                                True: "Drift Detected",
                                False: "No Drift"
                            })

                            st.dataframe(
                                results_df[
                                    [
                                        "feature",
                                        "type",
                                        "test",
                                        "statistic",
                                        "p_value",
                                        "status"
                                    ]
                                ],
                                use_container_width=True
                            )

                        else:
                            st.info(
                                "No features were available for analysis."
                            )

                        st.caption(
                            f"Statistical significance threshold: "
                            f"{drift_result['p_value_threshold']}"
                        )

                        st.download_button(
                            label="Download Drift Report (JSON)",
                            data=__import__("json").dumps(
                                drift_result,
                                indent=4
                            ),
                            file_name="custom_data_drift_report.json",
                            mime="application/json",
                            key="download_custom_drift_report"
                        )

                        with st.expander(
                            "View Analysis Limitations"
                        ):
                            st.json(drift_result["limitations"])

                    except requests.RequestException as error:
                        st.error(
                            f"Drift detection API request failed: {error}"
                        )

                        if error.response is not None:
                            st.error(error.response.text)

                    except (KeyError, ValueError, TypeError) as error:
                        st.error(
                            f"Could not display drift results: {error}"
                        )

        except Exception as error:
            st.error(
                f"Could not read uploaded datasets: {error}"
            )

    else:
        st.info(
            "Upload both a reference dataset and an incoming dataset "
            "to perform custom data drift detection."
        )

st.divider()
st.caption("Insight AI · AI-Powered Intelligent MLOps Assistant")
