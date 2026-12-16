import json
import math
import statistics

from datetime import datetime, timezone
from pathlib import Path

from app.services.ai_service import generate_answer
from evaluation.evaluator import evaluate_answer


BASE_DIR = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    BASE_DIR / "evaluation" / "golden_dataset.json"
)

REPORT_DIR = BASE_DIR / "reports"

VERSIONS = ["v0", "v1", "v2"]


def load_dataset():

    return json.loads(
        DATASET_PATH.read_text(encoding="utf-8")
    )


def percentile(values, p):

    if not values:
        return None

    values = sorted(values)

    index = max(
        0, math.ceil(len(values) * p / 100) - 1
    )

    return values[index]


def evaluate_version(version, dataset, *, temperature=0):

    results = []

    for case in dataset:

        try:
            response = generate_answer(
                question=case["question"],
                version=version,
                temperature=temperature,
            )

            result = evaluate_answer(
                case,
                response["answer"]
            )

            result["latency_ms"] = response["latency_ms"]
            result["usage"] = response["usage"]
            result["model"] = response["model"]
            result["error"] = None

        except Exception as error:

            result = {
                "id": case["id"],
                "category": case["category"],
                "question": case["question"],
                "expected": case["expected_answer"],
                "answerable": case["answerable"],
                "passed": False,
                "score": 0,
                "error": type(error).__name__
            }

        results.append(result)

        status = "PASS" if result["passed"] else "FAIL"

        print(
            f"[{version}] {case['id']} "
            f"{status} - {case['category']}"
        )

    successful = [
        r for r in results
        if r["error"] is None
    ]

    passed = sum(r["score"] for r in results)

    latencies = [
        r["latency_ms"] for r in successful
    ]

    unanswerable = [
        r for r in results
        if not r["answerable"]
    ]

    correct_refusals = sum(
        r.get("abstained", False)
        for r in unanswerable
    )

    return {
        "version": version,
        "total": len(dataset),
        "passed": passed,
        "failed": len(dataset) - passed,
        "accuracy": passed / len(dataset),
        "error_rate": (
            1 - len(successful) / len(dataset)
        ),
        "correct_refusal_rate": (
            correct_refusals / len(unanswerable)
            if unanswerable else None
        ),
        "avg_latency_ms": (
            round(statistics.mean(latencies))
            if latencies else None
        ),
        "p95_latency_ms": percentile(latencies, 95),
        "input_tokens": sum(
            r["usage"]["input_tokens"]
            for r in successful
        ),
        "output_tokens": sum(
            r["usage"]["output_tokens"]
            for r in successful
        ),
        "results": results
    }


def main():

    dataset = load_dataset()

    if not dataset:
        raise ValueError("Dataset cannot be empty")

    REPORT_DIR.mkdir(exist_ok=True)

    reports = []

    for version in VERSIONS:

        print(f"\nEvaluating {version}...\n")

        report = evaluate_version(
            version, dataset
        )

        reports.append(report)

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%d-%H%M%S"
    )

    report_path = (
        REPORT_DIR / f"evaluation-{timestamp}.json"
    )

    report_path.write_text(
        json.dumps(
            reports,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\n===== EVALUATION SUMMARY =====\n")

    for report in reports:

        print(
            f"{report['version']} | "
            f"Accuracy: {report['accuracy']:.0%} | "
            f"Avg latency: "
            f"{report['avg_latency_ms']}ms | "
            f"Errors: {report['error_rate']:.0%}"
        )

    print(f"\nReport saved: {report_path}")


if __name__ == "__main__":
    main()
