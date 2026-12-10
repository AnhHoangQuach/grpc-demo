import os
import time

from dotenv import load_dotenv
from openai import (
    OpenAI,
    RateLimitError,
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
)
from tenacity import (
    retry,
    retry_if_exception_type,
    wait_random_exponential,
    stop_after_attempt,
)

load_dotenv()

client = OpenAI(
    timeout=30.0,
    max_retries=0,
)

SYSTEM_PROMPT = """
You are an internal technical assistant.

Rules:
1. Answer only using the provided context.
2. Do not invent information.
3. If the context is insufficient, say:
   "Information not found in the documentation."
"""


@retry(
    retry=retry_if_exception_type((
        RateLimitError,
        APIConnectionError,
        APITimeoutError,
        InternalServerError,
    )),
    wait=wait_random_exponential(min=1, max=10),
    stop=stop_after_attempt(3),
    reraise=True,
)
def call_model(question: str, context: str):
    return client.chat.completions.create(
        model=os.environ["AI_MODEL"],
        messages=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": (
                    f"Context:\n{context}\n\n"
                    f"Question: {question}"
                ),
            },
        ],
        temperature=1,
        max_completion_tokens=500,
    )


def generate_answer(question: str, context: str):
    start = time.perf_counter()

    response = call_model(question, context)

    latency = time.perf_counter() - start

    return {
        "answer": response.choices[0].message.content,
        "model": response.model,
        "input_tokens": response.usage.prompt_tokens,
        "output_tokens": response.usage.completion_tokens,
        "total_tokens": response.usage.total_tokens,
        "latency_ms": round(latency * 1000),
    }