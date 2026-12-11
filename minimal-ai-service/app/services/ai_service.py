import os
import time

from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    timeout=30.0,
    max_retries=2
)

MODEL = os.getenv("AI_MODEL", "gpt-4.1-mini")

BASE_DIR = Path(__file__).resolve().parents[2]

KNOWLEDGE_FILE = BASE_DIR / "knowledge" / "policy.md"

SYSTEM_PROMPT = """
You are an e-commerce customer support assistant.

Rules:
- Answer based only on the provided knowledge.
- Do not invent information.
- Answer in the same language as the customer.
- If the knowledge is insufficient, say that
  the information is unavailable.
- Keep the answer concise and helpful.
"""


def load_knowledge() -> str:
    return KNOWLEDGE_FILE.read_text(encoding="utf-8")


def generate_answer(question: str) -> dict:

    start_time = time.perf_counter()

    knowledge = load_knowledge()

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": f"""
Knowledge:
{knowledge}

Customer question:
{question}
"""
            }
        ],
        temperature=0.2,
        max_completion_tokens=500
    )

    latency_ms = int(
        (time.perf_counter() - start_time) * 1000
    )

    return {
        "answer": response.choices[0].message.content or "",
        "model": response.model,
        "latency_ms": latency_ms,
        "usage": {
            "input_tokens": response.usage.prompt_tokens,
            "output_tokens": response.usage.completion_tokens,
            "total_tokens": response.usage.total_tokens
        }
    }