
def generate_recommendations(
    drift_report,
    performance_report,
    diagnostic_report=None,
    feature_analysis=None
):
    """
    Generate prioritised recommendations using
    model performance and data drift reports.
    """

    recommendations = []

    # 1. Model diagnostic analysis
    if diagnostic_report:
        findings = diagnostic_report.get("findings", [])

        for finding in findings:

            if finding["issue"] == "False Negatives Detected":
                recommendations.append({
                    "priority": "HIGH",
                    "issue": "High False Negatives",
                    "reason": finding["observation"],
                    "action": (
                        "Experiment with class weighting, "
                        "decision threshold tuning, and model "
                        "hyperparameter optimization to improve recall."
                    )
                })

            elif finding["issue"] == "Low Positive-Class Recall":
                recommendations.append({
                    "priority": "HIGH",
                    "issue": "Low Churn Detection Recall",
                    "reason": finding["observation"],
                    "action": (
                        "Evaluate alternative classification thresholds "
                        "and compare recall, precision, and F1-score "
                        "before selecting an improved model."
                    )
                })
        # 2. Feature error analysis
    if feature_analysis:

        numeric_analysis = feature_analysis.get(
            "numeric_feature_analysis", {}
        )

        false_negative = numeric_analysis.get("False Negative", {})
        correct = numeric_analysis.get("Correct", {})

        fn_charges = false_negative.get("monthly_charges")
        correct_charges = correct.get("monthly_charges")

        if (
            fn_charges is not None
            and correct_charges is not None
            and fn_charges > correct_charges
        ):
            recommendations.append({
                "priority": "MEDIUM",
                "issue": "High Charges in Missed Churn Cases",
                "reason": (
                    f"False-negative cases have average monthly charges "
                    f"of {fn_charges}, compared with {correct_charges} "
                    f"for correctly classified cases."
                ),
                "action": (
                    "Investigate monthly charges as a potential "
                    "predictive feature and test feature engineering "
                    "or model improvements."
                )
            })

    drifted_features = drift_report.get(
        "drifted_features", []
    )

    performance_degraded = performance_report.get(
        "performance_degraded", False
    )

    # 1. Model performance analysis
    if performance_degraded is True:
        recommendations.append({
            "priority": "HIGH",
            "issue": "Model Performance Degradation",
            "reason": (
                "The configured monitoring rule detected "
                "a decline in model performance."
            ),
            "action": (
                "Investigate the model's errors, evaluate it "
                "on new labelled data, and consider retraining."
            )
        })

    # 2. Monthly charges drift
    if "monthly_charges" in drifted_features:
        recommendations.append({
            "priority": "HIGH",
            "issue": "Monthly Charges Drift",
            "reason": (
                "The distribution of monthly charges has changed."
            ),
            "action": (
                "Investigate pricing changes and customer mix. "
                "Compare incoming and reference distributions."
            )
        })

    # 3. Support calls drift
    if "support_calls" in drifted_features:
        recommendations.append({
            "priority": "MEDIUM",
            "issue": "Support Calls Drift",
            "reason": (
                "The distribution of customer support calls has changed."
            ),
            "action": (
                "Investigate changes in support demand, "
                "service quality, and customer behaviour."
            )
        })

    # 4. Contract drift
    if "contract" in drifted_features:
        recommendations.append({
            "priority": "MEDIUM",
            "issue": "Contract Distribution Drift",
            "reason": (
                "The proportions of contract categories have changed."
            ),
            "action": (
                "Compare contract category counts and investigate "
                "changes in customer mix or contract offerings."
            )
        })

    # 5. General drift warning
    if drifted_features:
        recommendations.append({
            "priority": "HIGH",
            "issue": "Incoming Data Distribution Changes",
            "reason": (
                "One or more input features show statistically "
                "significant distribution changes."
            ),
            "action": (
                "Validate incoming data, check data quality, "
                "and investigate the affected features before "
                "relying on model predictions."
            )
        })

    # 6. No issues detected
    if not recommendations:
        recommendations.append({
            "priority": "LOW",
            "issue": "No Issues Flagged",
            "reason": (
                "The available monitoring reports did not "
                "flag performance degradation or feature drift."
            ),
            "action": (
                "Continue monitoring and evaluate performance "
                "when new labelled data becomes available."
            )
        })

    # 7. Production data limitation
    if drift_report.get("simulation_used", False):
        recommendations.append({
            "priority": "INFO",
            "issue": "Simulation Limitation",
            "reason": (
                "The incoming data used for drift detection "
                "was simulated."
            ),
            "action": (
                "Validate these findings using genuine production "
                "data before taking operational decisions."
            )
        })

    return {
        "total_recommendations": len(recommendations),
        "recommendations": recommendations
    }
