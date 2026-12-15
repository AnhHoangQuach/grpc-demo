import re


def normalize(text: str) -> str:

    text = text.strip().lower()

    return re.sub(r"\s+", " ", text)


def evaluate_answer(
    test_case: dict,
    actual_answer: str
) -> dict:

    actual = normalize(actual_answer)

    is_unknown = actual.rstrip(".!?") == "unknown"

    if not test_case["answerable"]:

        passed = is_unknown

    else:

        passed = any(
            re.search(pattern, actual)
            for pattern in test_case["accepted_patterns"]
        )

    return {
        "id": test_case["id"],
        "category": test_case["category"],
        "question": test_case["question"],
        "expected": test_case["expected_answer"],
        "actual": actual_answer,
        "answerable": test_case["answerable"],
        "abstained": is_unknown,
        "passed": passed,
        "score": int(passed)
    }