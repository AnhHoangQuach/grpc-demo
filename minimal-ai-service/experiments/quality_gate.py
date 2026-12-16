import math
import statistics


def check_quality_gate(scores):

    if not scores:
        raise ValueError("Scores cannot be empty")

    if not all(0 <= s <= 1 for s in scores):
        raise ValueError("Invalid quality score")

    ordered = sorted(scores)

    average_score = statistics.mean(scores)

    p10_index = max(
        0,
        math.ceil(len(ordered) * 0.10) - 1
    )

    p10_score = ordered[p10_index]

    standard_deviation = statistics.pstdev(scores)

    assert average_score >= 0.85, (
        f"Average quality too low: {average_score}"
    )

    assert p10_score >= 0.60, (
        f"Low-tail quality too low: {p10_score}"
    )

    return {
        "average_score": average_score,
        "p10_score": p10_score,
        "standard_deviation": standard_deviation,
        "passed": True
    }