"""Lab 1.5: run with Python 3.10+; mock mode needs no dependencies."""
import asyncio
import os
import random
import time
import uuid
from dataclasses import dataclass, asdict
from typing import Protocol


@dataclass(frozen=True)
class Request:
    system: str
    question: str
    max_tokens: int = 300


@dataclass(frozen=True)
class Result:
    answer: str
    model: str
    input_tokens: int
    output_tokens: int


class TemporaryError(Exception):
    pass


class RateLimited(TemporaryError):
    pass


class PermanentError(Exception):
    pass


class Unavailable(Exception):
    def __init__(self, attempts):
        super().__init__("No eligible model available")
        self.attempts = attempts


class Provider(Protocol):
    async def generate(self, request: Request, model: str) -> Result: ...


@dataclass(frozen=True)
class Target:
    provider: str
    model: str


class Router:
    def __init__(self, routes: dict[str, list[Target]]):
        self.routes = routes

    def select(self, tier: str) -> list[Target]:
        if tier not in self.routes:
            raise ValueError("Unknown tier")
        return list(dict.fromkeys(self.routes[tier]))


class CircuitBreaker:
    """Single-event-loop state; epoch ignores stale in-flight completions."""
    def __init__(self, threshold=2, cooldown=2.0):
        self.threshold, self.cooldown = threshold, cooldown
        self.failures = 0
        self.opened_at = None
        self.probe = False
        self.epoch = 0

    def acquire(self):
        if self.opened_at is not None:
            if time.monotonic() - self.opened_at < self.cooldown or self.probe:
                return None
            self.probe = True
            return self.epoch, True
        return self.epoch, False

    def finish(self, ticket, outcome):
        epoch, probe = ticket
        if epoch != self.epoch:
            return
        if probe:
            self.probe = False
        if outcome == "neutral":
            return
        if outcome == "success":
            self.failures = 0
            if probe:
                self.opened_at = None
                self.epoch += 1
            return
        self.failures += 1
        if probe or self.failures >= self.threshold:
            self.opened_at = time.monotonic()
            self.epoch += 1
            self.probe = False

    @property
    def state(self):
        if self.opened_at is None:
            return "CLOSED"
        if self.probe or time.monotonic() - self.opened_at >= self.cooldown:
            return "HALF_OPEN"
        return "OPEN"


class Gateway:
    def __init__(self, providers, router, *, timeout=10.0, total_timeout=25.0,
                 max_attempts=2, cooldown=2.0, backoff=0.1):
        self.providers, self.router = providers, router
        self.timeout, self.total_timeout = timeout, total_timeout
        self.max_attempts, self.backoff = max_attempts, backoff
        self.breakers = {
            target: CircuitBreaker(cooldown=cooldown)
            for targets in router.routes.values() for target in targets
        }

    async def generate(self, req: Request, tier="fast"):
        started = time.monotonic()
        deadline = started + self.total_timeout
        trace_id = uuid.uuid4().hex
        attempts = []
        for route_index, target in enumerate(self.router.select(tier)):
            if time.monotonic() >= deadline:
                break
            breaker = self.breakers[target]
            ticket = breaker.acquire()
            base = {"provider": target.provider, "model": target.model}
            if ticket is None:
                attempts.append({**base, "status": "circuit_open"})
                continue
            outcome = "neutral"
            try:
                # Exactly one attempt during HALF_OPEN.
                count = 1 if ticket[1] else self.max_attempts
                for i in range(count):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    attempt_start = time.monotonic()
                    try:
                        result = await asyncio.wait_for(
                            self.providers[target.provider].generate(req, target.model),
                            timeout=min(self.timeout, remaining),
                        )
                    except (TemporaryError, TimeoutError) as exc:
                        attempts.append({**base, "attempt": i+1,
                            "status": type(exc).__name__,
                            "latency_ms": round((time.monotonic()-attempt_start)*1000, 2)})
                        outcome = "failure"
                        # Avoid local retry storms on 429; try eligible fallback.
                        if isinstance(exc, RateLimited) or i+1 == count:
                            break
                        delay = self.backoff * 2**i * random.uniform(0.5, 1.5)
                        if time.monotonic() + delay >= deadline:
                            break
                        await asyncio.sleep(delay)
                    else:
                        outcome = "success"
                        attempts.append({**base, "attempt": i+1, "status": "ok",
                            "latency_ms": round((time.monotonic()-attempt_start)*1000, 2)})
                        return {**asdict(result), "provider": target.provider,
                                "trace_id": trace_id, "fallback_used": route_index > 0,
                                "latency_ms": round((time.monotonic()-started)*1000, 2),
                                "attempts": attempts}
            finally:
                breaker.finish(ticket, outcome)
        raise Unavailable(attempts)


class MockProvider:
    def __init__(self, name, outcomes=()):
        self.name = name
        self.outcomes = list(outcomes)
        self.calls = 0

    async def generate(self, request, model):
        self.calls += 1
        await asyncio.sleep(0.01)
        outcome = self.outcomes.pop(0) if self.outcomes else "ok"
        if outcome == "timeout":
            raise TemporaryError("simulated timeout")
        if outcome == "429":
            raise RateLimited("simulated rate limit")
        if outcome == "401":
            raise PermanentError("simulated authentication failure")
        return Result("Refunds take 3–5 business days.", model, 100, 12)


def classify_status(status):
    if status == 429:
        return RateLimited("provider rate limit")
    if status in (408, 409) or status >= 500:
        return TemporaryError(f"temporary HTTP {status}")
    return PermanentError(f"provider HTTP {status}")


class OpenAIAdapter:
    def __init__(self):
        import openai
        self.sdk = openai
        self.client = openai.AsyncOpenAI(max_retries=0)

    async def generate(self, request, model):
        try:
            r = await self.client.chat.completions.create(
                model=model,
                messages=[{"role":"system","content":request.system},
                          {"role":"user","content":request.question}],
                max_completion_tokens=request.max_tokens,
            )
        except self.sdk.APIConnectionError as exc:
            raise TemporaryError("OpenAI connection failure") from exc
        except self.sdk.APIStatusError as exc:
            if getattr(exc, "code", None) == "insufficient_quota":
                raise PermanentError("OpenAI quota exhausted") from exc
            raise classify_status(exc.status_code) from exc
        choice = r.choices[0]
        if choice.finish_reason != "stop" or not choice.message.content or not r.usage:
            raise PermanentError("Incomplete or unsupported OpenAI output")
        return Result(choice.message.content, r.model,
                      r.usage.prompt_tokens, r.usage.completion_tokens)

    async def close(self):
        await self.client.close()


class AnthropicAdapter:
    def __init__(self):
        import anthropic
        self.sdk = anthropic
        self.client = anthropic.AsyncAnthropic(max_retries=0)

    async def generate(self, request, model):
        try:
            r = await self.client.messages.create(
                model=model, system=request.system,
                messages=[{"role":"user","content":request.question}],
                max_tokens=request.max_tokens,
            )
        except self.sdk.APIConnectionError as exc:
            raise TemporaryError("Anthropic connection failure") from exc
        except self.sdk.APIStatusError as exc:
            raise classify_status(exc.status_code) from exc
        answer = "".join(block.text for block in r.content if block.type == "text")
        if r.stop_reason != "end_turn" or not answer:
            raise PermanentError("Incomplete or unsupported Anthropic output")
        return Result(answer, r.model, r.usage.input_tokens, r.usage.output_tokens)

    async def close(self):
        await self.client.close()


def make_mock_gateway(outcomes=(), **kwargs):
    a, b = MockProvider("primary", outcomes), MockProvider("backup")
    primary, backup = Target("primary", "mock-fast"), Target("backup", "mock-balanced")
    routes = {"fast":[primary, backup], "balanced":[backup, primary],
              "deep":[Target("backup", "mock-deep")]}
    return Gateway({"primary":a, "backup":b}, Router(routes), **kwargs)


def make_live_gateway():
    # Only configure models/providers approved for the input data.
    primary = Target("openai", os.environ["OPENAI_MODEL"])
    backup = Target("anthropic", os.environ["ANTHROPIC_MODEL"])
    # Same-quality fallback must be validated for each tier first.
    return Gateway(
        {"openai": OpenAIAdapter(), "anthropic": AnthropicAdapter()},
        Router({"fast":[primary, backup], "balanced":[backup, primary],
                "deep":[backup]}),
        cooldown=30,
    )


async def demo():
    req = Request("Answer only from policy: refund processing is 3–5 business days.",
                  "How long does a refund take?")
    gw = make_mock_gateway(["timeout", "timeout", "timeout", "timeout"],
                           cooldown=0.15, backoff=0.01)
    primary = Target("primary", "mock-fast")
    for i in range(3):
        r = await gw.generate(req)
        print(f"Request {i+1}: {r['provider']} / fallback={r['fallback_used']} / "
              f"breaker={gw.breakers[primary].state}")
        print("  attempts:", [a["status"] for a in r["attempts"]])
        assert r["fallback_used"]
    assert gw.providers["primary"].calls == 4
    await asyncio.sleep(0.16)
    assert gw.breakers[primary].state == "HALF_OPEN"
    r = await gw.generate(req)
    assert r["provider"] == "primary"
    assert gw.breakers[primary].state == "CLOSED"
    print("Recovery probe: primary / breaker=CLOSED")

    retry = make_mock_gateway(["timeout", "ok"], backoff=0)
    r = await retry.generate(req)
    assert not r["fallback_used"] and len(r["attempts"]) == 2
    print("Retry test: PASS")
    limited = make_mock_gateway(["429"])
    r = await limited.generate(req)
    assert r["fallback_used"] and limited.providers["primary"].calls == 1
    print("429 fallback test: PASS")
    permanent = make_mock_gateway(["401"])
    try:
        await permanent.generate(req)
    except PermanentError:
        assert permanent.providers["backup"].calls == 0
        print("401 no-fallback test: PASS")
    else:
        raise AssertionError("expected PermanentError")

    down = make_mock_gateway(["timeout", "timeout"], backoff=0)
    down.providers["backup"].outcomes = ["timeout", "timeout"]
    try:
        await down.generate(req)
    except Unavailable as exc:
        assert len(exc.attempts) == 4
        print("All providers down test: PASS")
    else:
        raise AssertionError("expected Unavailable")

    # Check single recovery probe and no stale completion resets.
    cb = CircuitBreaker(threshold=1, cooldown=0)
    stale = cb.acquire()
    cb.finish(cb.acquire(), "failure")
    probe = cb.acquire()
    assert probe[1] and cb.acquire() is None
    cb.finish(stale, "success")
    assert cb.acquire() is None
    cb.finish(probe, "success")
    assert cb.state == "CLOSED"
    print("Concurrent probe / stale completion test: PASS")


if __name__ == "__main__":
    asyncio.run(demo())
