import json
import math
import statistics

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from app.services.ai_service import generate_answer
from experiments.quality_scorer import score_answer


BASE_DIR = Path(__file__).resolve().parents[1]
REPORT_DIR = BASE_DIR / "reports"

TEMPERATURES = [0.0, 0.5, 1.0]

RUNS = 10

QUESTION = """
Explain how refunds are processed, including
the processing time and refund payment method.
""".strip()


def percentile(values, p):

    if not values:
        return None

    ordered = sorted(values)

    index = max(
        0,
        math.ceil(len(ordered) * p / 100) - 1
    )

    return ordered[index]


def run_experiment(temperature):

    results = []

    print(f"\nTemperature = {temperature}\n")

    for run in range(1, RUNS + 1):

        try:

            response = generate_answer(
                question=QUESTION,
                version="v2",
                temperature=temperature
            )

            quality = score_answer(
                response["answer"]
            )

            if response["finish_reason"] != "stop":
                quality["passed"] = False
                quality["score"] = 0.0

            result = {
                "run": run,
                **response,
                **quality,
                "error": None
            }

        except Exception as error:

            result = {
                "run": run,
                "temperature": temperature,
                "score": 0.0,
                "passed": False,
                "error": type(error).__name__
            }

        results.append(result)

        print(f"Run #{run}")
        print(result.get("answer", result["error"]))
        print(f"Score: {result['score']:.2f}")
        print("-" * 40)

    return build_report(
        temperature,
        results
    )


def build_report(temperature, results):

    successful = [
        r for r in results
        if r["error"] is None
    ]

    answers = [
        r["answer"].strip()
        for r in successful
    ]

    scores = [
        r["score"]
        for r in results
    ]

    counts = Counter(answers)

    unique_count = len(counts)

    most_common_count = (
        counts.most_common(1)[0][1]
        if counts else 0
    )

    passed_count = sum(
        r["passed"] for r in results
    )

    return {
        "temperature": temperature,
        "total_runs": len(results),
        "successful_runs": len(successful),

        "unique_outputs": unique_count,

        "diversity_rate": (
            unique_count / len(successful)
            if successful else None
        ),

        "consistency_rate": (
            most_common_count / len(successful)
            if successful else None
        ),

        "accuracy": passed_count / len(results),

        "mean_quality": statistics.mean(scores),

        "quality_std": statistics.pstdev(scores),

        "p10_quality": percentile(scores, 10),

        "min_quality": min(scores),

        "max_quality": max(scores),

        "error_rate": (
            1 - len(successful) / len(results)
        ),

        "avg_latency_ms": (
            statistics.mean(
                r["latency_ms"]
                for r in successful
            )
            if successful else None
        ),

        "avg_output_tokens": (
            statistics.mean(
                r["usage"]["output_tokens"]
                for r in successful
            )
            if successful else None
        ),

        "results": results
    }


def main():

    reports = []

    for temperature in TEMPERATURES:

        report = run_experiment(temperature)

        reports.append(report)

    REPORT_DIR.mkdir(exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%d-%H%M%S"
    )

    report_file = (
        REPORT_DIR
        / f"temperature-{timestamp}.json"
    )

    report_file.write_text(
        json.dumps(
            reports,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\n===== EXPERIMENT SUMMARY =====\n")

    for report in reports:

        print(
            f"T={report['temperature']} | "
            f"Unique: {report['unique_outputs']} | "
            f"Accuracy: {report['accuracy']:.0%} | "
            f"Mean: {report['mean_quality']:.2f} | "
            f"Std: {report['quality_std']:.3f} | "
            f"P10: {report['p10_quality']:.2f}"
        )

    print(f"\nSaved report: {report_file}")


if __name__ == "__main__":

    main()