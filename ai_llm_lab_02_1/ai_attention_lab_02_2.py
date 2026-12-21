"""Lab 02.2: NumPy self-attention, KV cache and context benchmark.
Python 3.10+; pip install numpy.
Offline: python ai_attention_lab_02_2.py
Tests: python ai_attention_lab_02_2.py --test
Optional real service: python ai_attention_lab_02_2.py --url http://127.0.0.1:8000/ask
"""
import os
# One BLAS thread by default for repeatability; set ATTENTION_THREADS explicitly to change.
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = os.environ.get("ATTENTION_THREADS", "1")

import argparse
import json
import math
import statistics
import time
import unittest
import urllib.request

import numpy as np


def softmax(scores):
    exps = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
    return exps / exps.sum(axis=-1, keepdims=True)


def scaled_dot_product_attention(q, k, v, causal=True, query_start=0):
    """Arrays (..., sequence, head_dim). query_start is absolute position of q[0].
    k/v represent positions 0..k_len-1; no padding in this educational lab.
    """
    q_len, k_len = q.shape[-2], k.shape[-2]
    if causal and not (0 <= query_start and query_start + q_len <= k_len):
        raise ValueError("Invalid causal positions")
    scores = (q @ np.swapaxes(k, -1, -2)) / math.sqrt(q.shape[-1])
    if causal:
        mask = np.arange(k_len)[None, :] > (query_start + np.arange(q_len))[:, None]
        scores = np.where(mask, -np.inf, scores)
    weights = softmax(scores)
    return weights @ v, weights


class MultiHeadSelfAttention:
    """One untrained attention layer, no position encoding, FFN or LM head."""
    def __init__(self, d_model=64, heads=4, seed=42):
        if d_model <= 0 or heads <= 0 or d_model % heads:
            raise ValueError("d_model must be divisible by positive heads")
        self.d_model, self.heads = d_model, heads
        self.d_head = d_model // heads
        rng = np.random.default_rng(seed)
        self.wq, self.wk, self.wv, self.wo = [
            rng.standard_normal((d_model, d_model), dtype=np.float32) / math.sqrt(d_model)
            for _ in range(4)
        ]

    def split(self, x):
        return x.reshape(-1, self.heads, self.d_head).transpose(1, 0, 2)

    def project(self, x):
        return self.split(x @ self.wq), self.split(x @ self.wk), self.split(x @ self.wv)

    def combine(self, y):
        return y.transpose(1, 0, 2).reshape(-1, self.d_model) @ self.wo

    def forward(self, x):
        q, k, v = self.project(x)
        y, weights = scaled_dot_product_attention(q, k, v)
        return self.combine(y), weights


class KVCache:
    """Preallocated K/V arrays for one sequence, one layer. No reallocations."""
    def __init__(self, model, capacity):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.model = model
        shape = (model.heads, capacity, model.d_head)
        self.k = np.empty(shape, dtype=np.float32)
        self.v = np.empty(shape, dtype=np.float32)
        self.length = 0

    def append(self, x):
        start = self.length
        end = start + len(x)
        if not len(x) or end > self.k.shape[1]:
            raise ValueError("Empty chunk or cache capacity exceeded")
        q, k, v = self.model.project(x)
        self.k[:, start:end, :] = k
        self.v[:, start:end, :] = v
        y, _ = scaled_dot_product_attention(
            q, self.k[:, :end, :], self.v[:, :end, :],
            causal=True, query_start=start
        )
        self.length = end
        return self.model.combine(y)


def demo():
    q = np.array([[1., 0.]], dtype=np.float32)
    k = np.array([[1., 0.], [0., 1.], [1., 1.]], dtype=np.float32)
    v = np.array([[10., 0.], [0., 10.], [5., 5.]], dtype=np.float32)
    y, weights = scaled_dot_product_attention(q, k, v, causal=False)
    print("QK^T:", q @ k.T)
    print("Weights:", np.round(weights, 5), "Output:", np.round(y, 5))
    layer = MultiHeadSelfAttention(d_model=8, heads=2)
    x = np.random.default_rng(5).standard_normal((4, 8), dtype=np.float32)
    y, a = layer.forward(x)
    print("Causal attention matrix, head 0:\n", np.round(a[0], 4))
    print("Output shape:", y.shape)
    cache = KVCache(layer, 4)
    chunked = np.concatenate([cache.append(x[:2]), cache.append(x[2:])])
    print("Full vs cached max absolute error:", np.max(np.abs(y-chunked)))


def timed(fn, repeats, setup=None):
    samples = []
    for _ in range(repeats + 1):  # one warm-up excluded
        if setup:
            setup()
        t = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t) * 1000)
    return float(statistics.median(samples[1:])), float(np.percentile(samples[1:], 95))


def benchmark(lengths, repeats):
    rng = np.random.default_rng(42)
    model = MultiHeadSelfAttention()
    print("\nOffline CPU attention benchmark, float32, 1 layer, 4 heads, d_model=64")
    print("n     prefill_ms p95_ms   next_full_ms  next_cached_ms  scores_MiB  KV_KiB")
    for n in lengths:
        x = rng.standard_normal((n+1, model.d_model), dtype=np.float32)
        cache = KVCache(model, n+1)
        p50, p95 = timed(lambda: model.forward(x[:n]), repeats)
        full, _ = timed(lambda: model.forward(x), repeats)
        cache.append(x[:n])
        cached, _ = timed(lambda: cache.append(x[n:]), repeats,
                          setup=lambda: setattr(cache, "length", n))
        score_mib = model.heads * n*n*4 / 2**20
        kv_kib = 2*n*model.d_model*4 / 2**10
        print(f"{n:5} {p50:10.3f} {p95:7.3f} {full:14.3f} {cached:15.3f} {score_mib:11.3f} {kv_kib:7.1f}")


def http_benchmark(url, repeats, lengths, context_field=None, question_field="question"):
    """Opt-in: POST JSON, assumes the service uses the supplied context.
    No streaming TTFT measurement here. Never run on data you cannot disclose.
    """
    if not url.startswith(("http://", "https://")):
        raise ValueError("Expected HTTP(S) URL")
    print("\nHTTP end-to-end benchmark: sizes are synthetic passage repetitions, NOT token counts.")
    print("repeats  p50_ms  p95_ms  reported input_tokens (if present)")
    for size in lengths:
        context = ("VPN access requires manager approval. " * size
                   + "\nAnnual leave policy: employees have 12 days per year.")
        question = "How many annual leave days are allowed under the supplied policy?"
        payload = {question_field: question}
        if context_field:
            payload[context_field] = context
        else:
            payload[question_field] = context + "\nQuestion: " + question
        samples, usage = [], []
        for i in range(repeats+1):
            req = urllib.request.Request(
                url, data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"}, method="POST"
            )
            start = time.perf_counter()
            with urllib.request.urlopen(req, timeout=120) as res:
                data = json.loads(res.read())
            elapsed = (time.perf_counter() - start)*1000
            if i:
                samples.append(elapsed)
                usage.append(data.get("usage", {}).get("input_tokens",
                             data.get("input_tokens", data.get("usage", {}).get("prompt_tokens"))))
        print(f"{size:7} {statistics.median(samples):8.1f} {np.percentile(samples,95):8.1f} {usage}")


class Tests(unittest.TestCase):
    def setUp(self):
        self.m = MultiHeadSelfAttention(16, 4)
        self.x = np.random.default_rng(2).standard_normal((10,16), dtype=np.float32)

    def test_normalized(self):
        _, a = self.m.forward(self.x)
        np.testing.assert_allclose(a.sum(axis=-1), 1, atol=1e-6)

    def test_causal(self):
        _, a = self.m.forward(self.x)
        self.assertTrue(np.all(np.triu(a, k=1) == 0))

    def test_future_invariance(self):
        y, _ = self.m.forward(self.x)
        changed = self.x.copy()
        changed[5:] += 10
        y2, _ = self.m.forward(changed)
        np.testing.assert_allclose(y[:5], y2[:5], atol=1e-5)

    def test_shape(self):
        y, a = self.m.forward(self.x)
        self.assertEqual(y.shape, (10,16))
        self.assertEqual(a.shape, (4,10,10))

    def test_cache_equivalence(self):
        y, _ = self.m.forward(self.x)
        cache = KVCache(self.m, 10)
        pieces = [cache.append(self.x[:4])]
        for i in range(4,10):
            pieces.append(cache.append(self.x[i:i+1]))
        np.testing.assert_allclose(np.concatenate(pieces), y, atol=2e-6)

    def test_chunked_cache(self):
        y, _ = self.m.forward(self.x)
        cache = KVCache(self.m,10)
        np.testing.assert_allclose(np.concatenate([cache.append(self.x[:3]),cache.append(self.x[3:])]), y, atol=2e-6)

    def test_capacity(self):
        cache = KVCache(self.m,2)
        with self.assertRaises(ValueError):
            cache.append(self.x[:3])

    def test_stable_softmax(self):
        np.testing.assert_allclose(softmax(np.array([[10000.,10000.]])), [[.5,.5]])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--test", action="store_true")
    p.add_argument("--lengths", type=int, nargs="+", default=None)
    p.add_argument("--repeats", type=int, default=7)
    p.add_argument("--url", help="Optional real HTTP endpoint; may incur API costs")
    p.add_argument("--context-field", help="JSON context field; default folds context into question")
    p.add_argument("--question-field", default="question")
    args = p.parse_args()
    if args.test:
        unittest.main(argv=["lab"], verbosity=2)
    else:
        lengths = args.lengths or ([10, 50, 100, 200] if args.url else [128,256,512,1024,2048])
        if args.repeats < 1 or any(n <= 0 for n in lengths):
            p.error("lengths and repeats must be positive")
        if args.url:
            http_benchmark(args.url,args.repeats,lengths,args.context_field,args.question_field)
        else:
            demo()
            benchmark(lengths,args.repeats)
