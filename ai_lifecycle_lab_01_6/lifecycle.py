"""Lab 1.6. Offline mock release lifecycle; no network or API keys."""
import argparse
import asyncio
import hashlib
import json
import math
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from gateway import Gateway, Router, Target, Request, Result, TemporaryError

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "evaluation/golden.json"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


@dataclass(frozen=True)
class Release:
    release_id: str
    provider: str
    model_version: str
    prompt_version: str
    knowledge_version: str
    max_tokens: int
    response_schema: str
    prompt: str
    knowledge: str

    @property
    def fingerprint(self):
        return digest(asdict(self))


def load_release(name):
    if name not in ("stable", "candidate", "bad"):
        raise ValueError("Unknown release")
    config = json.loads((ROOT / "releases" / f"{name}.json").read_text())
    return Release(**config,
        prompt=(ROOT / "prompts" / (config["prompt_version"] + ".txt")).read_text(),
        knowledge=(ROOT / "knowledge" / (config["knowledge_version"] + ".txt")).read_text())


# Independent scripted backend fixture. It does not read golden.json.
# The mock does NOT measure actual LLM behavior or prompt effectiveness.
class PolicyMock:
    ANSWERS = {
      "How long does refund processing take?":"REFUND_3_5",
      "Where will my refund go?":"ORIGINAL_METHOD",
      "Can I cancel before shipment?":"YES",
      "Can I cancel after shipment?":"NO",
      "How long is standard delivery?":"SHIPPING_2_4",
      "Is shipping free for exactly $50?":"NO",
      "Is shipping free for $60?":"YES",
      "How often does payment reconciliation run?":"EVERY_15",
      "What is the warranty period?":"UNKNOWN",
      "What is the maximum refund amount?":"UNKNOWN",
      "Can a shipped order be cancelled?":"NO",  # online paraphrase
      "Does a $50 basket get free delivery?":"NO",
    }
    def __init__(self, degraded=False):
        self.degraded = degraded

    async def generate(self, request, model):
        if self.degraded and model == "mock-v2":
            raise TemporaryError("simulated provider outage")
        answer = self.ANSWERS.get(request.question, "UNKNOWN")
        if model == "mock-v1" and request.question == "How long is standard delivery?":
            answer = "SHIPPING_7_10"
        if model == "mock-bad" and request.question in (
            "Can I cancel after shipment?", "What is the warranty period?"):
            answer = "YES"
        return Result(answer, model, 100, 5)


class ReleaseService:
    def __init__(self, release, degraded=False):
        self.release = release
        target = Target(release.provider, release.model_version)
        self.gateway = Gateway({release.provider: PolicyMock(degraded)},
            Router({"fast":[target]}), max_attempts=1, cooldown=30)

    async def answer(self, question):
        r = self.release
        result = await self.gateway.generate(Request(
            r.prompt + "\nPolicy:\n" + r.knowledge,
            question, r.max_tokens), tier="fast")
        return {**result, "release_id":r.release_id,
                "release_fingerprint":r.fingerprint,
                "prompt_version":r.prompt_version}


def p95(values):
    return sorted(values)[math.ceil(len(values)*.95)-1] if values else None


async def measure(service, cases):
    rows = []
    for case in cases:
        started = time.perf_counter()
        actual, error = None, None
        try:
            response = await service.answer(case["question"])
            actual = response["answer"].strip()
        except Exception as exc:
            error = type(exc).__name__
        passed = error is None and actual == case["expected"]
        rows.append({**case,"actual":actual,"passed":passed,"error":error,
                     "latency_ms":(time.perf_counter()-started)*1000})
    n = len(rows)
    if not n:
        raise ValueError("Empty evaluation batch")
    return {"release":service.release.release_id,
            "fingerprint":service.release.fingerprint,
            "n":n,"accuracy":sum(r["passed"] for r in rows)/n,
            "error_rate":sum(r["error"] is not None for r in rows)/n,
            "critical_failures":sum(r["critical"] and not r["passed"] for r in rows),
            "p95_ms":p95([r["latency_ms"] for r in rows]),"rows":rows}


def quality_gate(stable, candidate, online=False):
    reasons=[]
    minimum=20 if online else 10
    if min(stable["n"],candidate["n"]) < minimum:
        reasons.append("insufficient samples")
    if candidate["accuracy"] < .90:
        reasons.append("accuracy below 90%")
    if candidate["accuracy"] < stable["accuracy"] - .02 - 1e-12:
        reasons.append("regression greater than 2 percentage points")
    if candidate["critical_failures"]:
        reasons.append("critical failures")
    if candidate["error_rate"] > .01:
        reasons.append("error rate above 1%")
    return {"passed":not reasons,"reasons":reasons}


async def evaluate(stable, candidate):
    cases=json.loads(DATASET.read_text())
    a=await measure(ReleaseService(stable),cases)
    b=await measure(ReleaseService(candidate),cases)
    return {"dataset_sha256":digest(cases), "stable":a,"candidate":b,
            "gate":quality_gate(a,b)}


def bucket(session_id):
    return int(hashlib.sha256(session_id.encode()).hexdigest(),16)%100


class Deployment:
    """Local single-process deployment state. No external traffic changes."""
    def __init__(self, stable):
        self.stable=stable
        self.candidate=None
        self.previous=None
        self.weight=0

    def start(self, candidate, report):
        if self.candidate is not None:
            raise RuntimeError("Canary already active")
        if (not report["gate"]["passed"]
            or report["stable"]["fingerprint"]!=self.stable.fingerprint
            or report["candidate"]["fingerprint"]!=candidate.fingerprint
            or report["dataset_sha256"]!=digest(json.loads(DATASET.read_text()))
            or not quality_gate(report["stable"],report["candidate"])["passed"]):
            raise RuntimeError("Evaluation gate failed or stale report")
        self.candidate=candidate
        self.weight=10

    def route(self, session_id):
        if self.candidate is not None and bucket(session_id)<self.weight:
            return self.candidate
        return self.stable

    def review(self, stable_report, candidate_report):
        if self.candidate is None:
            raise RuntimeError("No active canary")
        if (stable_report["fingerprint"]!=self.stable.fingerprint
            or candidate_report["fingerprint"]!=self.candidate.fingerprint):
            raise RuntimeError("Report release mismatch")
        gate=quality_gate(stable_report,candidate_report,online=True)
        if not gate["passed"]:
            self.rollback_canary()
            return "ROLLBACK",gate
        if self.weight==10:
            self.weight=50
            return "EXPAND_TO_50",gate
        self.previous=self.stable
        self.stable=self.candidate
        self.candidate=None
        self.weight=0
        return "PROMOTE",gate

    def rollback_canary(self):
        self.weight=0
        self.candidate=None

    def rollback_release(self):
        if self.candidate is not None or self.previous is None:
            raise RuntimeError("No previous stable release or active canary")
        self.stable,self.previous=self.previous,self.stable


async def simulate_window(deploy, degraded=False):
    # Controlled synthetic traffic; reference labels known only for this lab.
    traffic=[
        {"id":"online-cancel","question":"Can a shipped order be cancelled?",
         "expected":"NO","critical":True},
        {"id":"online-shipping","question":"Does a $50 basket get free delivery?",
         "expected":"NO","critical":True},
    ]
    a,b=[],[]
    for i in range(400):
        user=f"user-{i}"
        case=traffic[i%len(traffic)]
        (b if deploy.route(user)==deploy.candidate else a).append(case)
    stable=await measure(ReleaseService(deploy.stable),a)
    candidate=await measure(ReleaseService(deploy.candidate,degraded),b)
    decision,gate=deploy.review(stable,candidate)
    print(f"window: stable={stable['n']}, candidate={candidate['n']}, "
          f"accuracy={candidate['accuracy']:.0%}, errors={candidate['error_rate']:.0%}, "
          f"decision={decision}")
    return decision,gate


async def demo():
    stable,candidate,bad=map(load_release,("stable","candidate","bad"))
    report=await evaluate(stable,candidate)
    print(f"Offline: stable={report['stable']['accuracy']:.0%}, "
          f"candidate={report['candidate']['accuracy']:.0%}, gate={report['gate']['passed']}")
    rejected=await evaluate(stable,bad)
    print("Bad candidate:",rejected["gate"])
    dp=Deployment(stable)
    try:
        dp.start(bad,rejected)
    except RuntimeError:
        print("Bad release blocked before deployment")
    else:
        raise AssertionError("Bad release accepted")
    dp.start(candidate,report)
    assert (await simulate_window(dp))[0]=="EXPAND_TO_50"
    assert (await simulate_window(dp))[0]=="PROMOTE"
    print("Stable after promotion:",dp.stable.release_id)
    dp.rollback_release()
    print("Stable after manual rollback:",dp.stable.release_id)
    dp=Deployment(stable)
    dp.start(candidate,report)
    assert (await simulate_window(dp,degraded=True))[0]=="ROLLBACK"
    assert dp.route("any-user")==stable
    print("Stable after automatic rollback:",dp.stable.release_id)


async def main():
    p=argparse.ArgumentParser()
    p.add_argument("command",choices=["evaluate","demo"],nargs="?",default="demo")
    p.add_argument("--candidate",choices=["candidate","bad"],default="candidate")
    p.add_argument("--report",default="reports/evaluation.json")
    args=p.parse_args()
    if args.command=="demo":
        await demo()
        return
    report=await evaluate(load_release("stable"),load_release(args.candidate))
    path=Path(args.report)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,indent=2,ensure_ascii=False))
    print(json.dumps({"stable_accuracy":report["stable"]["accuracy"],
                      "candidate_accuracy":report["candidate"]["accuracy"],
                      "gate":report["gate"]},indent=2))
    if not report["gate"]["passed"]:
        raise SystemExit(1)


if __name__=="__main__":
    asyncio.run(main())
