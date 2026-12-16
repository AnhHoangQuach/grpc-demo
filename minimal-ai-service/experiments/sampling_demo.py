import math
import random

from collections import Counter


TOKENS = ["Hanoi", "Ho", "the", "Da", "a"]

LOGITS = [3.0, 1.5, 1.0, 0.5, 0.0]


def softmax(logits, temperature):

    if temperature < 0:
        raise ValueError("Temperature must be >= 0")

    if temperature == 0:
        max_index = logits.index(max(logits))

        return [
            1.0 if i == max_index else 0.0
            for i in range(len(logits))
        ]

    max_logit = max(logits)

    exp_values = [
        math.exp((value - max_logit) / temperature)
        for value in logits
    ]

    total = sum(exp_values)

    return [
        value / total
        for value in exp_values
    ]


def sample_tokens(temperature, runs=1000):

    probabilities = softmax(
        LOGITS,
        temperature
    )

    rng = random.Random(42)

    outputs = rng.choices(
        TOKENS,
        weights=probabilities,
        k=runs
    )

    counts = Counter(outputs)

    print(f"\nTemperature: {temperature}")

    for token, probability in zip(TOKENS, probabilities):

        print(
            f"{token:8} | "
            f"Probability: {probability:6.2%} | "
            f"Sampled: {counts[token]:4}"
        )


if __name__ == "__main__":

    for temperature in [0, 0.2, 0.7, 1.0, 2.0]:

        sample_tokens(temperature)