import re


TIME_PATTERNS = [
    r"3\s*(?:-|–|—|to)\s*5\s+(?:business|working)\s+days",
    r"three to five (?:business|working) days",
    r"between 3 and 5 (?:business|working) days"
]

METHOD_PATTERNS = [
    r"original payment method",
    r"original form of payment",
    r"original payment source",
    r"same payment method"
]


def match_any(patterns, text):

    return any(
        re.search(pattern, text)
        for pattern in patterns
    )


def score_answer(answer: str) -> dict:

    normalized = re.sub(
        r"\s+",
        " ",
        answer.strip().lower()
    )

    time_correct = match_any(
        TIME_PATTERNS,
        normalized
    )

    method_correct = match_any(
        METHOD_PATTERNS,
        normalized
    )

    score = (
        0.5 * int(time_correct)
        + 0.5 * int(method_correct)
    )

    return {
        "time_correct": time_correct,
        "method_correct": method_correct,
        "score": score,
        "passed": score >= 1.0
    }