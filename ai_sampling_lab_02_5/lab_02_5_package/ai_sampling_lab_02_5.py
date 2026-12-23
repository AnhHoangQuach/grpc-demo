"""Local NumPy sampling laboratory; no API key or network required."""
from ai_training_lab_02_3 import MiniLM, SPECIAL, chat_prefix, HELDOUT, SFT
from ai_gateway_lab_01_5 import Gateway, Router, Target, Request, Result, PermanentError
import numpy as np
import argparse
import asyncio
import json
from dataclasses import dataclass, asdict
from pathlib import Path
import unittest


@dataclass(frozen=True)
class SamplingConfig:
    temperature: float = 0.0
    top_k: int = 0              # 0 disables top-k
    top_p: float = 1.0
    repetition_penalty: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0

    def __post_init__(self):
        if not all(np.isfinite(v) for v in asdict(self).values()):
            raise ValueError("Parameters must be finite")
        if (self.temperature < 0 or not isinstance(self.top_k, int)
            or self.top_k < 0 or not 0 < self.top_p <= 1
            or self.repetition_penalty <= 0):
            raise ValueError("Invalid sampling parameters")


def softmax(z):
    z = np.asarray(z, dtype=float)
    if z.ndim != 1 or np.isnan(z).any() or np.isposinf(z).any() or not np.isfinite(z).any():
        raise ValueError("Expected a finite candidate; -inf is a mask")
    e = np.exp(z - z.max())
    return e / e.sum()


def distribution(logits, config, history=(), allowed=None):
    z = np.asarray(logits, dtype=float).copy()
    if z.ndim != 1 or not np.isfinite(z).all():
        raise ValueError("Expected 1D finite logits")
    if history and (min(history) < 0 or max(history) >= len(z)):
        raise ValueError("Invalid history token")
    counts = np.bincount(list(history), minlength=len(z)) if len(history) else np.zeros(len(z))
    seen = counts > 0
    z[seen] = np.where(z[seen] < 0, z[seen]*config.repetition_penalty,
                       z[seen]/config.repetition_penalty)
    z -= config.frequency_penalty * counts + config.presence_penalty * seen
    if allowed is not None:
        ids = list(allowed)
        if any(i < 0 or i >= len(z) for i in ids):
            raise ValueError("Invalid allowed token")
        mask = np.ones(len(z), dtype=bool)
        mask[ids] = False
        z[mask] = -np.inf
    if not np.isfinite(z).any():
        raise ValueError("No valid token")
    if config.temperature == 0:
        p = np.zeros_like(z)
        p[z.argmax()] = 1.0
        return p
    # Subtract max before division to avoid positive overflow.
    with np.errstate(over="ignore"):
        z = (z - z.max()) / config.temperature
    if config.top_k:
        order = np.argsort(-z, kind="stable")
        z[order[config.top_k:]] = -np.inf
    p = softmax(z)
    if config.top_p < 1:
        order = np.argsort(-p, kind="stable")
        # Keep first token crossing threshold (inclusive).
        n = min(len(p), np.searchsorted(np.cumsum(p[order]), config.top_p) + 1)
        p[order[n:]] = 0
        p /= p.sum()
    return p


def sample(logits, config, rng, history=(), allowed=None):
    p = distribution(logits, config, history, allowed)
    return int(p.argmax()) if config.temperature == 0 else int(rng.choice(len(p), p=p))


class Choices:
    """Finite-choice token grammar, NOT a general JSON grammar."""
    def __init__(self, tok, texts):
        self.eos = tok.ids["<eos>"]
        self.paths = [tok.encode(t) for t in texts]
        if not self.paths or any(not p or any(tok.vocab[i] in SPECIAL for i in p) for p in self.paths):
            raise ValueError("Choices must be nonempty known ordinary tokens")

    def next_ids(self, prefix):
        n = len(prefix)
        return {p[n] if len(p)>n else self.eos for p in self.paths if p[:n] == prefix}


@dataclass
class Generation:
    text: str
    token_ids: list
    raw_token_ids: list
    input_tokens: int
    finish_reason: str


def generate(model, tok, prompt, config, *, seed=42, max_new=16, stops=(), choices=None):
    if max_new < 1:
        raise ValueError("max_new must be positive")
    if choices is not None and stops:
        raise ValueError("Do not combine grammar with user stop sequences")
    eos = tok.ids["<eos>"]
    stop_ids = [tok.encode(t) for t in stops]
    if any(not s or any(tok.vocab[i] in SPECIAL for i in s) for s in stop_ids):
        raise ValueError("Stops must be nonempty known ordinary tokens")
    context = tok.encode(prompt)
    normal = {i for i, t in enumerate(tok.vocab) if t not in SPECIAL} | {eos}
    rng = np.random.default_rng(seed)
    new, raw = [], []
    reason = "length"
    for _ in range(max_new):
        x = (context + new)[-model.context:]
        x = [tok.ids["<pad>"]]*(model.context-len(x)) + x
        logits, _, _ = model.forward(np.array([x]))
        allowed = normal if choices is None else normal & choices.next_ids(new)
        token = sample(logits[0], config, rng, new, allowed)
        raw.append(token)
        if token == eos:
            reason = "eos"
            break
        new.append(token)
        matched = [s for s in stop_ids if new[-len(s):] == s]
        if matched:
            del new[-len(max(matched, key=len)):]
            reason = "stop_sequence"
            break
    return Generation(tok.decode(new), new, raw, len(context), reason)


def structured(model, tok, question, config, *, seed=42, max_new=16):
    labels = {"manager approval .": "MANAGER_APPROVAL",
              "receipts .": "RECEIPTS", "twelve days .": "TWELVE_DAYS"}
    result = generate(model, tok, chat_prefix(question), config, seed=seed,
                      max_new=max_new, choices=Choices(tok, labels))
    if result.finish_reason != "eos" or result.text not in labels:
        raise ValueError("Incomplete constrained completion")
    obj = {"policy_answer": labels[result.text]}
    # Exact small schema. Syntax/type/enum checks are NOT factual validation.
    assert set(obj) == {"policy_answer"} and obj["policy_answer"] in labels.values()
    return json.dumps(obj), result


class LocalMiniLMAdapter:
    def __init__(self, models, policies):
        self.models, self.policies = models, policies

    async def generate(self, request, model):
        if request.system.strip():
            raise PermanentError("Toy chat template has no system role")
        checkpoint, cfg = self.policies[model]
        lm, tok = self.models[checkpoint]
        try:
            g = await asyncio.to_thread(generate, lm, tok, chat_prefix(request.question), cfg,
                                        seed=None, max_new=request.max_tokens)
        except ValueError as exc:
            raise PermanentError(str(exc)) from exc
        return Result(g.text, model, g.input_tokens, len(g.raw_token_ids))


def load_models(root):
    return {name: MiniLM.load(root/f"{name}.npz") for name in ("base", "instruct", "dpo")}


def make_gateway(models):
    policies = {"sft-greedy-v1": ("instruct", SamplingConfig()),
                "sft-sampling-v1": ("instruct", SamplingConfig(0.9, 10, .9)),
                "dpo-greedy-v1": ("dpo", SamplingConfig())}
    return Gateway({"local": LocalMiniLMAdapter(models, policies)},
                   Router({"precise": [Target("local", "sft-greedy-v1")],
                           "creative": [Target("local", "sft-sampling-v1")],
                           "aligned": [Target("local", "dpo-greedy-v1")]}))


def benchmark(models, trials=100):
    configs = {"greedy": SamplingConfig(), "T=0.5": SamplingConfig(.5),
               "T=1": SamplingConfig(1), "T=1.5": SamplingConfig(1.5),
               "top-k=5": SamplingConfig(1, 5), "top-p=.9": SamplingConfig(1, 0, .9),
               "penalties": SamplingConfig(1, 0, 1, 1.2, .25, .2)}
    out = []
    for name, (lm, tok) in models.items():
        for label, cfg in configs.items():
            # A known SFT prompt, same seeds/config per checkpoint.
            x = [generate(lm, tok, chat_prefix("what is vpn policy ?"), cfg,
                          seed=i, max_new=12) for i in range(trials)]
            # Golden held-out prompts, greedy or sampling with common seeds.
            y = [generate(lm, tok, chat_prefix(q), cfg, seed=i, max_new=12).text == a
                 for q, a in HELDOUT for i in range(10)]
            repeats = [len(g.token_ids)-len(set(g.token_ids)) for g in x]
            out.append({"model": name, "config": label, "trials": trials,
                        "unique": len({g.text for g in x}),
                        "exact_pct": 100*sum(g.text=="manager approval ." for g in x)/trials,
                        "heldout_exact_pct": 100*sum(y)/len(y),
                        "eos_pct": 100*sum(g.finish_reason=="eos" for g in x)/trials,
                        "mean_raw_tokens": round(np.mean([len(g.raw_token_ids) for g in x]), 2),
                        "mean_repeated_tokens": round(np.mean(repeats), 2),
                        "examples": list(dict.fromkeys(g.text for g in x))[:3]})
    return out


class Tests(unittest.TestCase):
    def test_softmax(self):
        self.assertTrue(np.allclose(softmax([1000,1000]), [.5,.5]))
    def test_greedy(self):
        np.testing.assert_array_equal(distribution([1,2,3], SamplingConfig()), [0,0,1])
    def test_topk(self):
        self.assertEqual(np.count_nonzero(distribution([2,2,3], SamplingConfig(1,2))), 2)
    def test_topp(self):
        p = distribution(np.log([.6,.3,.1]), SamplingConfig(1,0,.8))
        np.testing.assert_allclose(p, [2/3,1/3,0])
    def test_penalties(self):
        p = distribution([2,-2,0], SamplingConfig(1,0,1,2,.25,.5), [0,0,1])
        np.testing.assert_allclose(p, softmax([0,-4.75,0]))
    def test_mask(self):
        np.testing.assert_array_equal(distribution([1,2,3], SamplingConfig(), allowed={0}), [1,0,0])
    def test_seed(self):
        z=[1,2,3]; c=SamplingConfig(1)
        a,b=np.random.default_rng(4),np.random.default_rng(4)
        self.assertEqual([sample(z,c,a) for _ in range(20)], [sample(z,c,b) for _ in range(20)])
    def test_generation(self):
        lm,tok = MiniLM.load(Path(__file__).parent/"checkpoints/instruct.npz")
        g=generate(lm,tok,chat_prefix("what is vpn policy ?"),SamplingConfig())
        self.assertEqual(g.text,"manager approval .")
        self.assertEqual(g.finish_reason,"eos")
        g=generate(lm,tok,chat_prefix("what is vpn policy ?"),SamplingConfig(),stops=["manager approval"])
        self.assertEqual((g.text,g.finish_reason),("","stop_sequence"))
        self.assertEqual(len(g.raw_token_ids),2)
        g=generate(lm,tok,chat_prefix("what is vpn policy ?"),SamplingConfig(),max_new=1)
        self.assertEqual(g.finish_reason,"length")
        obj,_=structured(lm,tok,"what is vpn policy ?",SamplingConfig())
        self.assertEqual(json.loads(obj)["policy_answer"],"MANAGER_APPROVAL")
        with self.assertRaises(ValueError):
            structured(lm,tok,"what is vpn policy ?",SamplingConfig(),max_new=1)
    def test_gateway(self):
        models=load_models(Path(__file__).parent/"checkpoints")
        g=make_gateway(models)
        result=asyncio.run(g.generate(Request("", "what is vpn policy ?",12),tier="precise"))
        self.assertEqual(result["answer"],"manager approval .")
        self.assertEqual(result["output_tokens"],4)
        with self.assertRaises(PermanentError):
            asyncio.run(g.generate(Request("policy", "what is vpn policy ?",12),tier="precise"))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoints",type=Path,default=Path(__file__).parent/"checkpoints")
    p.add_argument("--test",action="store_true")
    p.add_argument("--benchmark",action="store_true")
    p.add_argument("--report",type=Path)
    p.add_argument("--ask",default="what is vpn policy ?")
    p.add_argument("--tier",choices=["precise","creative","aligned"],default="precise")
    args=p.parse_args()
    if args.test:
        unittest.main(argv=["lab"],exit=True)
    models=load_models(args.checkpoints)
    if args.benchmark:
        rows=benchmark(models)
        print(json.dumps(rows, indent=2))
        if args.report:
            args.report.write_text(json.dumps(rows, indent=2)+"\n")
        return
    result=asyncio.run(make_gateway(models).generate(Request("",args.ask,12),tier=args.tier))
    print(json.dumps(result,indent=2))
    lm,tok=models["instruct"]
    print("Structured example (closed enum, not open Q&A):",structured(lm,tok,args.ask,SamplingConfig())[0])


if __name__ == "__main__":
    main()
