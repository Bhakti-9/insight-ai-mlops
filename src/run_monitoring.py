
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"

SCRIPTS = [
    "detect_drift.py",
    "monitor_performance.py",
    "root_cause_analysis.py",
]


def run_monitoring():
    results = []

    for script in SCRIPTS:
        script_path = SRC_DIR / script

        if not script_path.exists():
            return {
                "status": "error",
                "failed_script": script,
                "results": results,
                "message": f"Script not found: {script_path}",
            }

        process = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
        )

        results.append({
            "script": script,
            "return_code": process.returncode,
            "output": process.stdout.strip(),
            "error": process.stderr.strip(),
        })

        if process.returncode != 0:
            return {
                "status": "error",
                "failed_script": script,
                "results": results,
                "message": f"{script} failed. Check its error output.",
            }

    return {
        "status": "success",
        "message": "All monitoring steps completed successfully.",
        "results": results,
    }


if __name__ == "__main__":
    import json
    print(json.dumps(run_monitoring(), indent=2))
