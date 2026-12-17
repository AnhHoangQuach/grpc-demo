import json
import os
import time

from dotenv import load_dotenv
from openai import AsyncOpenAI

from app.services.ai_service import build_messages

load_dotenv()

client = AsyncOpenAI(
    timeout=30.0,
    max_retries=0
)

MODEL = os.getenv("AI_MODEL", "gpt-4.1-mini")

INPUT_PRICE = float(
    os.getenv("INPUT_PRICE_PER_MILLION", "0.4")
)

OUTPUT_PRICE = float(
    os.getenv("OUTPUT_PRICE_PER_MILLION", "1.6")
)


def calculate_cost(input_tokens, output_tokens):

    return (
        input_tokens * INPUT_PRICE
        + output_tokens * OUTPUT_PRICE
    ) / 1_000_000


def encode_event(event_type, **data):

    return json.dumps(
        {"type": event_type, **data},
        ensure_ascii=False
    ) + "\n"


async def stream_answer(question: str):

    started_at = time.perf_counter()

    first_content_at = None
    last_content_at = None
    usage = None
    finish_reason = None
    actual_model = MODEL

    try:

        stream = await client.chat.completions.create(
            model=MODEL,
            messages=build_messages(question, "v2"),
            temperature=0,
            max_completion_tokens=300,
            stream=True,
            stream_options={
                "include_usage": True
            }
        )

        async with stream:

            async for chunk in stream:

                actual_model = chunk.model

                if chunk.usage is not None:
                    usage = chunk.usage

                if not chunk.choices:
                    continue

                choice = chunk.choices[0]

                if choice.finish_reason is not None:
                    finish_reason = choice.finish_reason

                content = choice.delta.content

                if not content:
                    continue

                now = time.perf_counter()

                if first_content_at is None:
                    first_content_at = now

                last_content_at = now

                yield encode_event(
                    "delta",
                    content=content
                )

        completed_at = time.perf_counter()

        if usage is None:
            raise RuntimeError("Token usage unavailable")

        if first_content_at is None:
            raise RuntimeError("No text generated")

        input_tokens = usage.prompt_tokens
        output_tokens = usage.completion_tokens

        ttft = first_content_at - started_at

        generation_time = (
            last_content_at - first_content_at
        )

        estimated_tps = (
            (output_tokens - 1) / generation_time
            if generation_time > 0 and output_tokens > 1
            else None
        )

        yield encode_event(
            "metrics",
            model=actual_model,
            ttft_ms=round(ttft * 1000, 2),
            latency_ms=round(
                (completed_at - started_at) * 1000,
                2
            ),
            estimated_generation_tps=estimated_tps,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
            estimated_cost_usd=calculate_cost(
                input_tokens,
                output_tokens
            ),
            finish_reason=finish_reason
        )

    except Exception as error:

        yield encode_event(
            "error",
            error_type=type(error).__name__
        )