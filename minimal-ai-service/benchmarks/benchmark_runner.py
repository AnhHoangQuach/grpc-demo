import argparse
import asyncio
import json
import math
import statistics
import time

from datetime import datetime, timezone
from pathlib import Path

import httpx


BASE_URL = "http://127.0.0.1:8000"

QUESTION = """
Explain the refund policy, including processing
time and the payment method used for refunds.
""".strip()

REPORT_DIR = (
    Path(__file__).resolve().parents[1]
    / "reports"
)


def percentile(values, p):

    if not values:
        return None

    ordered = sorted(values)

    index = max(
        0,
        math.ceil(len(ordered) * p / 100) - 1
    )

    return round(ordered[index], 2)


def average(values):

    return (
        round(statistics.mean(values), 2)
        if values else None
    )


async def benchmark_request(
    client,
    request_id,
    semaphore,
    question
):

    queued_at = time.perf_counter()

    async with semaphore:

        started_at = time.perf_counter()

        queue_wait_ms = (
            started_at - queued_at
        ) * 1000

        first_content_at = None
        metrics = None
        error = None
        answer_parts = []

        try:

            async with client.stream(
                "POST",
                "/api/chat/stream",
                json={"question": question}
            ) as response:

                response.raise_for_status()

                async for line in response.aiter_lines():

                    if not line:
                        continue

                    event = json.loads(line)

                    event_type = event["type"]

                    if event_type == "delta":

                        if first_content_at is None:
                            first_content_at = (
                                time.perf_counter()
                            )

                        answer_parts.append(
                            event["content"]
                        )

                    elif event_type == "metrics":

                        metrics = event

                    elif event_type == "error":

                        error = event["error_type"]

            if metrics is None and error is None:
                error = "IncompleteStream"

            elif (
                metrics is not None
                and metrics.get("finish_reason") != "stop"
            ):
                error = "AbnormalFinish"

            if first_content_at is None and error is None:
                error = "EmptyOutput"

        except Exception as exc:

            error = type(exc).__name__

        completed_at = time.perf_counter()

        return {
            "request_id": request_id,
            "success": error is None,
            "error": error,
            "answer": "".join(answer_parts),
            "queue_wait_ms": round(
                queue_wait_ms, 2
            ),
            "client_ttft_ms": (
                round(
                    (first_content_at - started_at)
                    * 1000,
                    2
                )
                if first_content_at is not None
                else None
            ),
            "client_latency_ms": round(
                (completed_at - started_at) * 1000,
                2
            ),
            "submitted_latency_ms": round(
                (completed_at - queued_at) * 1000,
                2
            ),
            "server_metrics": metrics
        }


def build_report(results, concurrency, elapsed):

    successful = [
        r for r in results
        if r["success"]
    ]

    latencies = [
        r["client_latency_ms"]
        for r in successful
    ]

    ttfts = [
        r["client_ttft_ms"]
        for r in successful
        if r["client_ttft_ms"] is not None
    ]

    usage_records = [
        r["server_metrics"]
        for r in results
        if r["server_metrics"] is not None
    ]

    input_tokens = sum(
        r["input_tokens"]
        for r in usage_records
    )

    output_tokens = sum(
        r["output_tokens"]
        for r in usage_records
    )

    total_cost = sum(
        r["estimated_cost_usd"]
        for r in usage_records
    )

    generation_speeds = [
        r["estimated_generation_tps"]
        for r in usage_records
        if r["estimated_generation_tps"] is not None
    ]

    return {
        "concurrency": concurrency,

        "total_requests": len(results),
        "successful_requests": len(successful),
        "failed_requests": (
            len(results) - len(successful)
        ),

        "error_rate": (
            1 - len(successful) / len(results)
        ),

        "elapsed_seconds": round(elapsed, 3),

        "successful_rps": round(
            len(successful) / elapsed, 3
        ),

        "latency": {
            "avg_ms": average(latencies),
            "p50_ms": percentile(latencies, 50),
            "p95_ms": percentile(latencies, 95),
            "p99_ms": percentile(latencies, 99)
        },

        "ttft": {
            "avg_ms": average(ttfts),
            "p50_ms": percentile(ttfts, 50),
            "p95_ms": percentile(ttfts, 95),
            "p99_ms": percentile(ttfts, 99)
        },

        "queue": {
            "avg_wait_ms": average([
                r["queue_wait_ms"]
                for r in results
            ]),
            "p95_wait_ms": percentile([
                r["queue_wait_ms"]
                for r in results
            ], 95)
        },

        "tokens": {
            "input": input_tokens,
            "output": output_tokens,
            "total": input_tokens + output_tokens,

            "avg_generation_tps": average(
                generation_speeds
            ),

            "aggregate_output_tps": round(
                output_tokens / elapsed, 3
            ),

            "observed_tokens_per_minute": round(
                (input_tokens + output_tokens)
                / elapsed * 60,
                2
            ),

            "p95_tokens_per_request": percentile([
                r["total_tokens"]
                for r in usage_records
            ], 95)
        },

        "cost": {
            "known_estimated_cost_usd": round(
                total_cost, 8
            ),
            "avg_cost_per_reported_request": (
                total_cost / len(usage_records)
                if usage_records else None
            ),
            "requests_with_usage": len(usage_records),
            "missing_usage_requests": (
                len(results) - len(usage_records)
            )
        },

        "results": results
    }


async def run_benchmark(requests, concurrency):

    semaphore = asyncio.Semaphore(concurrency)

    limits = httpx.Limits(
        max_connections=concurrency,
        max_keepalive_connections=concurrency
    )

    async with httpx.AsyncClient(
        base_url=BASE_URL,
        timeout=httpx.Timeout(60.0),
        limits=limits
    ) as client:

        # Kiểm tra server trước khi benchmark
        health = await client.get("/health")
        health.raise_for_status()

        started_at = time.perf_counter()

        tasks = [
            benchmark_request(
                client,
                request_id=i + 1,
                semaphore=semaphore,
                question=QUESTION
            )
            for i in range(requests)
        ]

        results = await asyncio.gather(*tasks)

        elapsed = time.perf_counter() - started_at

    return build_report(
        results,
        concurrency,
        elapsed
    )


async def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--requests",
        type=int,
        default=10
    )

    parser.add_argument(
        "--concurrency",
        type=int,
        default=1
    )

    args = parser.parse_args()

    if not 1 <= args.concurrency <= args.requests:
        parser.error(
            "Concurrency must be between 1 "
            "and the number of requests"
        )

    report = await run_benchmark(
        args.requests,
        args.concurrency
    )

    REPORT_DIR.mkdir(exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%d-%H%M%S-%f"
    )

    report_path = (
        REPORT_DIR
        / f"benchmark-c{args.concurrency}-{timestamp}.json"
    )

    report_path.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    summary = {
        key: value
        for key, value in report.items()
        if key != "results"
    }

    print(json.dumps(summary, indent=2))
    print(f"\nReport saved: {report_path}")


if __name__ == "__main__":

    asyncio.run(main())