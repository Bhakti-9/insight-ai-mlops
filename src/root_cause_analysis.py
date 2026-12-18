
import json
from pathlib import Path


# ---------------------------------------
# 1. Define project paths
# ---------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DRIFT_PATH = BASE_DIR / "models" / "drift_report.json"
PERFORMANCE_PATH = BASE_DIR / "models" / "performance_report.json"
OUTPUT_PATH = BASE_DIR / "models" / "root_cause_report.json"


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def analyze_root_cause():
    # 2. Load existing reports
    drift_report = load_json(DRIFT_PATH)
    performance_report = load_json(PERFORMANCE_PATH)

    drifted_features = drift_report.get("drifted_features", [])

    baseline_f1 = performance_report.get("baseline_f1_score", 0)
    current_f1 = performance_report.get(
        "current_metrics", {}
    ).get("f1_score", 0)

    performance_degraded = performance_report.get(
        "performance_degraded", False
    )

    # 3. Prepare findings and recommendations
    findings = []
    recommendations = []
    possible_causes = []

    if drifted_features:
        findings.append(
            "Changes were detected in incoming feature distributions."
        )

        for feature in drifted_features:
            if feature == "monthly_charges":
                possible_causes.append(
                    "Monthly charges have changed. "
                    "Check pricing changes or customer mix."
                )
                recommendations.append(
                    "Review monthly_charges distributions "
                    "and confirm whether pricing has changed."
                )

            elif feature == "support_calls":
                possible_causes.append(
                    "Support-call frequency has changed. "
                    "Check for service issues or changes in support usage."
                )
                recommendations.append(
                    "Review support-call trends and investigate "
                    "whether customer support demand has increased."
                )

            elif feature == "contract":
                possible_causes.append(
                    "Contract category proportions have changed. "
                    "Check whether the customer mix or contract offerings changed."
                )
                recommendations.append(
                    "Compare contract category counts with the reference data."
                )

            else:
                possible_causes.append(
                    f"The distribution of {feature} has changed."
                )
                recommendations.append(
                    f"Investigate the change in {feature}."
                )
    else:
        findings.append(
            "No feature drift was flagged in the drift report."
        )

    # 4. Analyze model performance
    if performance_degraded:
        findings.append(
            "The configured performance rule flagged a potential "
            "drop in model performance."
        )
        possible_causes.append(
            "The model may be less effective on the evaluated data. "
            "Feature drift could be one contributing factor."
        )
        recommendations.append(
            "Evaluate the model on a separate, newly labelled dataset "
            "before deciding whether retraining is necessary."
        )
    else:
        findings.append(
            "The configured performance rule did not flag degradation."
        )
        recommendations.append(
            "Continue monitoring and evaluate on new labelled data "
            "to confirm whether performance remains stable."
        )

    # 5. Build root cause report
    report = {
        "project": "Insight AI",
        "baseline_f1_score": baseline_f1,
        "current_f1_score": current_f1,
        "performance_degraded": performance_degraded,
        "drifted_features": drifted_features,
        "findings": findings,
        "possible_causes": possible_causes,
        "recommendations": recommendations,
        "note": (
            "Possible causes are hypotheses based on observed drift. "
            "They are not proven causal explanations. "
            "Current performance was evaluated on a held-out validation "
            "split, not new production data."
        ),
    }

    # 6. Save report
    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    # 7. Display results
    print("\n========== ROOT CAUSE ANALYSIS ==========")

    print("\nFindings:")
    for finding in findings:
        print("-", finding)

    print("\nPossible causes:")
    for cause in possible_causes:
        print("-", cause)

    print("\nRecommendations:")
    for recommendation in recommendations:
        print("-", recommendation)

    print(f"\nReport saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    required_files = [DRIFT_PATH, PERFORMANCE_PATH]

    missing_files = [
        str(path) for path in required_files if not path.exists()
    ]

    if missing_files:
        raise FileNotFoundError(
            "Required reports are missing: " + ", ".join(missing_files)
        )

    analyze_root_cause()
