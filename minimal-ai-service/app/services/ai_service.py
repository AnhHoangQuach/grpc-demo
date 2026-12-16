import os
import time

from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    timeout=30.0,
    max_retries=0
)

MODEL = os.getenv("AI_MODEL", "gpt-4.1-mini")

BASE_DIR = Path(__file__).resolve().parents[2]
KNOWLEDGE_FILE = BASE_DIR / "knowledge" / "policy.md"

BASIC_PROMPT = """
You are an e-commerce customer support assistant.
Answer the customer's question concisely.

Answer in the customer's language.
If you cannot answer, return exactly UNKNOWN.
"""

GROUNDED_PROMPT = """
You are an e-commerce customer support assistant.

Rules:
1. Answer only using the provided knowledge.
2. Never invent business policies.
3. If the knowledge does not contain the answer,
   return exactly UNKNOWN.
4. Answer in the customer's language.
5. Correct any false assumptions in the question.
6. Keep the answer concise.
"""


def build_messages(question: str, version: str):

    if version == "v0":
        system_prompt = BASIC_PROMPT
        user_prompt = question

    elif version == "v1":
        system_prompt = BASIC_PROMPT

        knowledge = KNOWLEDGE_FILE.read_text(
            encoding="utf-8"
        )

        user_prompt = f"""
        Knowledge:
        {knowledge}

        Question:
        {question}
        """

    elif version == "v2":
        system_prompt = GROUNDED_PROMPT

        knowledge = KNOWLEDGE_FILE.read_text(
            encoding="utf-8"
        )

        user_prompt = f"""
        Knowledge:
        {knowledge}

        Question:
        {question}
        """

    else:
        raise ValueError(f"Unknown version: {version}")

    return [
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": user_prompt
        }
    ]


def generate_answer(
    question: str,
    version: str = "v2",
    temperature: float = 0.0
):

    start = time.perf_counter()

    response = client.chat.completions.create(
        model=MODEL,
        messages=build_messages(
            question,
            version
        ),
        temperature=temperature,
        max_completion_tokens=300
    )

    return {
        "answer": response.choices[0].message.content or "",
        "model": response.model,
        "temperature": temperature,
        "finish_reason": response.choices[0].finish_reason,
        "latency_ms": round(
            (time.perf_counter() - start) * 1000
        ),
        "usage": {
            "input_tokens": response.usage.prompt_tokens,
            "output_tokens": response.usage.completion_tokens,
            "total_tokens": response.usage.total_tokens
        }
    }