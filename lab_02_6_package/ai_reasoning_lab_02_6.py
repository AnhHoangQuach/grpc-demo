"""Adaptive reasoning router: offline, simulated provider profiles, real orchestration.
Python 3.10+, standard library only. No LLM inference/API charges."""
import argparse
import asyncio
import json
import math
import random
import re
import statistics
import time
import unittest
from collections import Counter
from dataclasses import dataclass, asdict
from pathlib import Path
from ai_gateway_lab_01_5 import Request, Result, Gateway, Router, Target, PermanentError

@dataclass(frozen=True)
class Task(Request):
    intent: str = "qa"
    payload: dict = None

@dataclass(frozen=True)
class UsageResult(Result):
    reasoning_tokens: int = 0
    visible_tokens: int = 0
    estimated_cost_usd: float = 0.0

# Synthetic pricing per million proxy tokens and injected latency (seconds).
PROFILES = {
    "slm": (.10, .40, .006),
    "standard": (.50, 2.00, .015),
    "reasoning": (2.00, 8.00, .045),
    "vision": (1.00, 4.00, .022),
}

def token_proxy(text):
    return len(re.findall(r"\w+|[^\w\s]", text))

def extract(text, flexible):
    pattern = r"BOOKING: ([A-Z0-9]+)" if not flexible else r"(?:BOOKING\s*[:=]\s*)([A-Z0-9]+)"
    match = re.search(pattern, text, re.I if flexible else 0)
    return {"booking": match[1].upper()} if match else {"error": "unparsed"}

def solve(task, model):
    p = task.payload
    if task.intent == "extract":
        return extract(p["text"], model != "slm")
    if task.intent == "qa":
        # Deterministic retrieval over provided policy rows, not LLM/RAG.
        return {"answer": p["policy"].get(p["key"], "UNKNOWN")}
    if task.intent == "calculate":
        # Standard stub deliberately omits the second-stage recovery.
        n, initial, retry = p["total"], p["initial_pct"], p["retry_pct"]
        successes = n * initial / 100
        if model == "reasoning":
            successes += (n - successes) * retry / 100
        return {"success": round(successes, 4)}
    if task.intent == "plan":
        # Standard stub optimizes price alone; reasoning stub filters constraints.
        options = p["options"]
        if model == "reasoning":
            options = [o for o in options if o["hours"] <= p["max_hours"] and o["price"] <= p["budget"]]
        return {"option": min(options, key=lambda o: o["price"])["id"] if options else "NONE"}
    if task.intent == "image":
        if model != "vision":
            raise PermanentError("Image-capable route required")
        # Synthetic grayscale image: count dark pixel cells; NOT a vision LLM.
        return {"dark_cells": sum(v < 128 for row in p["pixels"] for v in row)}
    raise PermanentError("Unsupported task")

class SimulatedAdapter:
    async def generate(self, request, model):
        in_rate, out_rate, delay = PROFILES[model]
        answer = json.dumps(solve(request, model), sort_keys=True)
        input_tokens = token_proxy(request.question + json.dumps(request.payload))
        visible = token_proxy(answer)
        hidden = (80 + input_tokens) if model == "reasoning" else 0
        if visible + hidden > request.max_tokens:
            answer = json.dumps({"error": "budget_exceeded"})
            # Error envelope is application metadata, not generated model text.
            hidden = min(hidden, max(0, request.max_tokens))
            visible = 0
        output = visible + hidden
        cost = (input_tokens * in_rate + output * out_rate) / 1_000_000
        await asyncio.sleep(delay)
        return UsageResult(answer, model, input_tokens, output, hidden, visible, cost)

def choose(task):
    if task.intent == "image" or "pixels" in task.payload:
        return "vision"
    if task.intent == "extract":
        return "slm"
    if task.intent == "calculate":
        return "reasoning" if task.payload.get("retry_pct", 0) > 0 else "standard"
    if task.intent == "plan":
        return "reasoning" if {"budget", "max_hours"} <= task.payload.keys() else "standard"
    return "standard"

def validate(task, obj):
    # Schema/contract checks only; never reads gold answers.
    key, typ = {"extract": ("booking", str), "qa": ("answer", str),
                "calculate": ("success", (float,int)), "plan": ("option", str),
                "image": ("dark_cells", int)}[task.intent]
    return isinstance(obj, dict) and set(obj) == {key} and isinstance(obj[key], typ)

class AdaptiveService:
    def __init__(self):
        self.gateway = Gateway({"sim": SimulatedAdapter()},
            Router({m: [Target("sim",m)] for m in PROFILES}), max_attempts=1)

    async def generate(self, task, strategy="adaptive"):
        start = time.perf_counter()
        route = choose(task)
        if route != "vision" and strategy != "adaptive":
            route = {"all-standard": "standard", "all-reasoning": "reasoning"}[strategy]
        calls = []
        result = await self.gateway.generate(task, tier=route)
        calls.append(result)
        answer = json.loads(result["answer"])
        # Bounded schema-based quality escalation; no gold leakage.
        if strategy == "adaptive" and route == "slm" and not validate(task, answer):
            result = await self.gateway.generate(task, tier="standard")
            calls.append(result)
            answer = json.loads(result["answer"])
        return {"answer": answer, "valid": validate(task, answer),
            "initial_route": route, "final_route": result["model"],
            "escalated": len(calls)>1, "calls": [c["model"] for c in calls],
            "latency_ms": (time.perf_counter()-start)*1000,
            **{k: sum(c[k] for c in calls) for k in
               ("estimated_cost_usd","input_tokens","output_tokens","reasoning_tokens","visible_tokens")}}

def golden():
    rows = []
    def add(intent, question, payload, expected):
        rows.append({"id": f"case-{len(rows)+1:02d}", "intent": intent,
                     "question": question, "payload": payload, "expected": expected})
    for i in range(10):
        # Two new formats trigger cheap-then-standard escalation.
        code = f"VN{i+100}"
        line = f"BOOKING: {code}" if i<8 else f"booking = {code}"
        add("extract","Extract booking code", {"text":line+"; airline sample"}, {"booking":code})
    policy = {"vpn": "manager approval", "leave": "12 days", "expense": "receipt required"}
    for k in ["vpn","leave","expense","refund","vpn","expense","leave","travel"]:
        add("qa",f"Look up policy for {k}", {"key":k,"policy":policy},
            {"answer":policy[k] if k in policy else "UNKNOWN"})
    for n,a,b,gold in [(10000,97,60,9880),(1000,90,50,950),(2000,95,80,1980),
                       (500,80,25,425),(400,75,40,340),(100,60,75,90)]:
        add("calculate","Calculate successful requests after recovery",
            {"total":n,"initial_pct":a,"retry_pct":b}, {"success":gold})
    for i in range(4):
        add("plan","Choose lowest-price itinerary respecting budget and max travel time",
            {"options":[{"id":"A","price":80+i,"hours":9},
                        {"id":"B","price":100+i,"hours":4},
                        {"id":"C","price":120+i,"hours":3}],
             "max_hours":5, "budget":110+i}, {"option":"B"})
    for pixels,n in [([[0,255],[255,0]],2),([[255,255],[255,255]],0),
                     ([[0,0],[0,255]],3),([[0,0],[0,0]],4)]:
        add("image","Count dark cells in image", {"pixels":pixels}, {"dark_cells":n})
    return rows

def make_task(row, max_tokens=512):
    return Task("",row["question"],max_tokens,row["intent"],row["payload"])

async def benchmark(rows):
    report = {}
    for strategy in ("all-standard","all-reasoning","adaptive"):
        service = AdaptiveService()
        results = []
        for row in rows:
            r = await service.generate(make_task(row),strategy)
            results.append({"id":row["id"], "intent":row["intent"], **r,
                "correct":r["valid"] and r["answer"] == row["expected"]})
        times = sorted(r["latency_ms"] for r in results)
        count = len(results)
        per_intent = {}
        for intent in sorted({r["intent"] for r in results}):
            group=[r for r in results if r["intent"]==intent]
            per_intent[intent] = sum(r["correct"] for r in group)/len(group)
        sums = {k:sum(r[k] for r in results) for k in
                ("estimated_cost_usd","input_tokens","output_tokens","reasoning_tokens","visible_tokens")}
        report[strategy] = {"requests":count,"accuracy":sum(r["correct"] for r in results)/count,
            "valid_rate":sum(r["valid"] for r in results)/count,
            "mean_latency_ms":statistics.mean(times), "p95_latency_ms":times[math.ceil(.95*count)-1],
            "cost_per_1000_usd":sums["estimated_cost_usd"]*1000/count,
            "calls":dict(Counter(c for r in results for c in r["calls"])),
            "escalations":sum(r["escalated"] for r in results),
            "by_intent_accuracy":per_intent, **sums, "details":results}
    return report

def self_consistency(n, seed):
    # Toy independent candidate generator for arithmetic. No real LLM.
    rng=random.Random(seed)
    candidates=[rng.choices([9880,9700,9820],weights=[.6,.25,.15])[0] for _ in range(n)]
    return Counter(candidates).most_common(1)[0][0],candidates

def voting_demo(trials=1000):
    return {str(n):sum(self_consistency(n,i)[0]==9880 for i in range(trials))/trials
            for n in (1,3,5,9)}

class Tests(unittest.TestCase):
    def test_routes(self):
        for row in golden():
            route=choose(make_task(row))
            if row["intent"]=="image": self.assertEqual(route,"vision")
            if row["intent"] in {"calculate","plan"}: self.assertEqual(route,"reasoning")
    def test_simple_calculation(self):
        t=Task("", "Calculate initial success", 512, "calculate",
               {"total":100,"initial_pct":90,"retry_pct":0})
        self.assertEqual(choose(t),"standard")
        r=asyncio.run(AdaptiveService().generate(t))
        self.assertEqual(r["answer"],{"success":90})
    def test_escalation(self):
        row=golden()[8]
        r=asyncio.run(AdaptiveService().generate(make_task(row)))
        self.assertEqual(r["calls"],["slm","standard"])
        self.assertEqual(r["answer"],row["expected"])
        self.assertGreater(r["estimated_cost_usd"],0)
    def test_accounting(self):
        row=next(r for r in golden() if r["intent"]=="calculate")
        r=asyncio.run(AdaptiveService().generate(make_task(row)))
        self.assertEqual(r["output_tokens"],r["reasoning_tokens"]+r["visible_tokens"])
        self.assertGreater(r["reasoning_tokens"],0)
    def test_budget_failure(self):
        row=next(r for r in golden() if r["intent"]=="calculate")
        r=asyncio.run(AdaptiveService().generate(make_task(row,16)))
        self.assertFalse(r["valid"])
    def test_unknown(self):
        row=next(r for r in golden() if r["expected"]=={"answer":"UNKNOWN"})
        r=asyncio.run(AdaptiveService().generate(make_task(row)))
        self.assertEqual(r["answer"],{"answer":"UNKNOWN"})
    def test_visual(self):
        row=next(r for r in golden() if r["intent"]=="image")
        r=asyncio.run(AdaptiveService().generate(make_task(row),"all-reasoning"))
        self.assertEqual(r["final_route"],"vision")
        self.assertEqual(r["answer"],row["expected"])
    def test_adaptive(self):
        service=AdaptiveService()
        async def run():
            for row in golden():
                r=await service.generate(make_task(row))
                self.assertEqual(r["answer"],row["expected"])
        asyncio.run(run())
    def test_vote(self):
        self.assertEqual(self_consistency(5,42),self_consistency(5,42))
        self.assertEqual(len(self_consistency(5,42)[1]),5)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--test",action="store_true")
    p.add_argument("--benchmark",action="store_true")
    p.add_argument("--vote",action="store_true")
    p.add_argument("--case",default="case-19")
    p.add_argument("--strategy",choices=["adaptive","all-standard","all-reasoning"],default="adaptive")
    p.add_argument("--report",type=Path)
    p.add_argument("--dataset",type=Path,default=Path(__file__).parent/"golden.json")
    args=p.parse_args()
    if args.test: unittest.main(argv=["lab"],exit=True)
    rows=json.loads(args.dataset.read_text())
    if args.vote:
        print(json.dumps(voting_demo(),indent=2)); return
    if args.benchmark:
        report=asyncio.run(benchmark(rows))
        if args.report: args.report.write_text(json.dumps(report,indent=2)+"\n")
        print(json.dumps({k:{a:b for a,b in v.items() if a!="details"} for k,v in report.items()},indent=2))
    else:
        row=next(r for r in rows if r["id"]==args.case)
        print(json.dumps(asyncio.run(AdaptiveService().generate(make_task(row),args.strategy)),indent=2))

if __name__=="__main__":
    main()
