"""Lab 02.3: train a tiny neural language model from scratch with NumPy.
Python 3.10+, pip install numpy. No API key, no pretrained models.
python ai_training_lab_02_3.py [--output checkpoints]
python ai_training_lab_02_3.py --test
python ai_training_lab_02_3.py --load checkpoints/instruct.npz --ask "how many leave days ?"
"""
import os
for env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[env] = "1"
import argparse
import json
import math
import re
import tempfile
import unittest
from pathlib import Path
import numpy as np

SPECIAL = ["<pad>", "<unk>", "<bos>", "<eos>", "<user>", "<assistant>"]
CORPUS = [
    "employees have twelve annual leave days .",
    "annual leave policy provides twelve days .",
    "company vpn access requires manager approval .",
    "remote vpn access requires manager approval .",
    "expense claims require receipts .",
    "travel expenses require receipts .",
    "python is a programming language .",
    "postgresql is a relational database .",
    "how many leave days ? what is vpn policy ?",
    "what is expense policy ? how many leave days ?",
    "what is python ? what is postgresql ?",
    "how many annual leave days ? what does vpn require ?",
    "what do expenses require ? what is leave policy ?",
]
SFT = [
    ("how many leave days ?", "twelve days ."),
    ("how many annual leave days ?", "twelve days ."),
    ("what is leave policy ?", "twelve days ."),
    ("what is vpn policy ?", "manager approval ."),
    ("what does vpn require ?", "manager approval ."),
    ("what is expense policy ?", "receipts ."),
    ("what do expenses require ?", "receipts ."),
    ("what is python ?", "a programming language ."),
    ("what is postgresql ?", "a relational database ."),
]
# Exact prompts not seen in SFT or pretraining; all answers use known tokens.
HELDOUT = [
    ("how many annual leave days", "twelve days ."),
    ("what does remote vpn require ?", "manager approval ."),
    ("what do travel expenses require ?", "receipts ."),
    ("what is python language ?", "a programming language ."),
]


def tokenize(text):
    return re.findall(r"<[^>]+>|[a-z0-9]+|[^\w\s]", text.lower())


class Tokenizer:
    def __init__(self, vocab):
        self.vocab = list(vocab)
        self.ids = {t: i for i, t in enumerate(self.vocab)}

    def encode(self, text):
        return [self.ids.get(t, self.ids["<unk>"]) for t in tokenize(text)]

    def decode(self, ids):
        return " ".join(self.vocab[i] for i in ids if self.vocab[i] not in SPECIAL)


def build_tokenizer():
    # Toy vocab learned from PRETRAINING text only. Reserve chat control tokens.
    words = sorted(set(w for line in CORPUS for w in tokenize(line)) - set(SPECIAL))
    return Tokenizer(SPECIAL + words)


def chat_prefix(question):
    # A toy chat template, not a format for any real provider.
    # Reject role marker injection in this minimal serializer.
    if "<" in question or ">" in question:
        raise ValueError("Special markers not allowed in user text")
    return f"<bos> <user> {question} <assistant>"


def make_examples(tok, context, pairs=None):
    """Emit sliding input windows and next-token labels.
    SFT starts targets immediately after assistant marker, includes EOS.
    """
    xs, ys = [], []
    entries = [(f"<bos> {line} <eos>", 1) for line in CORPUS] if pairs is None else [
        (chat_prefix(q) + f" {answer} <eos>", len(tok.encode(chat_prefix(q))))
        for q, answer in pairs
    ]
    for sequence, first_target in entries:
        ids = tok.encode(sequence)
        for i in range(first_target, len(ids)):
            prefix = ids[max(0, i-context):i]
            xs.append([tok.ids["<pad>"]] * (context-len(prefix)) + prefix)
            ys.append(ids[i])
    return np.asarray(xs, dtype=np.int64), np.asarray(ys, dtype=np.int64)


class MiniLM:
    """Fixed-window neural language model (embedding + MLP), NOT Transformer."""
    def __init__(self, vocab_size, context=8, emb_dim=12, hidden=48, seed=42):
        self.vocab_size, self.context, self.emb_dim, self.hidden = vocab_size, context, emb_dim, hidden
        rng = np.random.default_rng(seed)
        d = context*emb_dim
        self.p = {
            "E": rng.normal(0, .2, (vocab_size, emb_dim)),
            "W1": rng.normal(0, 1/math.sqrt(d), (d, hidden)),
            "b1": np.zeros(hidden),
            "W2": rng.normal(0, 1/math.sqrt(hidden), (hidden, vocab_size)),
            "b2": np.zeros(vocab_size),
        }

    def forward(self, x):
        flat = self.p["E"][x].reshape(len(x), -1)
        h = np.tanh(flat @ self.p["W1"] + self.p["b1"])
        z = h @ self.p["W2"] + self.p["b2"]
        return z, flat, h

    def loss_and_grads(self, x, y):
        z, flat, h = self.forward(x)
        # Numerically stable log-softmax, then mean cross-entropy.
        shifted = z - z.max(axis=1, keepdims=True)
        logp = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        loss = -logp[np.arange(len(y)), y].mean()
        dz = np.exp(logp)
        dz[np.arange(len(y)), y] -= 1
        dz /= len(y)
        dh = dz @ self.p["W2"].T
        da = dh * (1-h*h)
        dflat = da @ self.p["W1"].T
        de = np.zeros_like(self.p["E"])
        # Embeddings can be reused by many positions: accumulate gradients.
        np.add.at(de, x, dflat.reshape(len(x), self.context, self.emb_dim))
        grads = {"E": de, "W1": flat.T @ da, "b1": da.sum(axis=0),
                 "W2": h.T @ dz, "b2": dz.sum(axis=0)}
        return float(loss), grads

    def train(self, x, y, steps, lr, seed=7, batch=32):
        rng = np.random.default_rng(seed)
        history = []
        checkpoints = {0, steps//4, steps//2, 3*steps//4, steps}
        for step in range(steps+1):
            if step in checkpoints:
                loss, _ = self.loss_and_grads(x, y)
                history.append((step, loss))
            if step == steps:
                break
            ix = rng.integers(len(x), size=batch)
            _, grads = self.loss_and_grads(x[ix], y[ix])
            for name in self.p:
                self.p[name] -= lr*grads[name]
        return history

    def generate(self, tok, prompt, max_new=12):
        ids = tok.encode(prompt)
        new = []
        for _ in range(max_new):
            x = ids[-self.context:]
            x = [tok.ids["<pad>"]] * (self.context-len(x)) + x
            z, _, _ = self.forward(np.asarray([x]))
            # Greedy decoding, no updates to weights.
            next_id = int(z[0].argmax())
            if next_id == tok.ids["<eos>"]:
                break
            ids.append(next_id)
            new.append(next_id)
        return tok.decode(new)

    def save(self, path, tok):
        np.savez_compressed(path, vocab=np.asarray(tok.vocab),
            config=np.asarray([self.context, self.emb_dim, self.hidden]), **self.p)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            tok = Tokenizer(data["vocab"].tolist())
            m = cls(len(tok.vocab), *map(int, data["config"]))
            m.p = {k: data[k].copy() for k in m.p}
        return m, tok


def evaluate(model, tok, pairs):
    rows = []
    for q, expected in pairs:
        response = model.generate(tok, chat_prefix(q))
        rows.append({"question": q, "expected": expected, "prediction": response,
                     "correct": response == expected})
    return sum(r["correct"] for r in rows)/len(rows), rows


def run(output, pre_steps, sft_steps):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    tok = build_tokenizer()
    base = MiniLM(len(tok.vocab))
    x, y = make_examples(tok, base.context)
    print(f"Vocabulary: {len(tok.vocab)}; parameters: {sum(p.size for p in base.p.values())}")
    print(f"Pretraining windows: {len(y)}")
    pre_hist = base.train(x, y, pre_steps, lr=.15)
    print("Pre-training loss:", [(s, round(v,4)) for s,v in pre_hist])
    base.save(output/"base.npz", tok)
    sx, sy = make_examples(tok, base.context, pairs=SFT)
    print(f"SFT assistant-only target windows: {len(sy)}")
    b_train, b_rows = evaluate(base, tok, SFT)
    b_test, b_held = evaluate(base, tok, HELDOUT)
    print("Base SFT loss:", round(base.loss_and_grads(sx,sy)[0],4))
    print("Base raw completion:", base.generate(tok, "<bos> employees have"))
    instruct, _ = MiniLM.load(output/"base.npz")
    sft_hist = instruct.train(sx, sy, sft_steps, lr=.07, seed=11)
    instruct.save(output/"instruct.npz", tok)
    i_train, i_rows = evaluate(instruct, tok, SFT)
    i_test, i_held = evaluate(instruct, tok, HELDOUT)
    print("SFT loss:", [(s, round(v,4)) for s,v in sft_hist])
    print(f"Exact match: seen base={b_train:.1%}, instruct={i_train:.1%}; heldout base={b_test:.1%}, instruct={i_test:.1%}")
    for a,b in zip(b_held,i_held):
        print(f"Q: {a['question']}\n  base: {a['prediction']!r}\n  instruct: {b['prediction']!r}\n  expected: {b['expected']!r}")
    metrics = {"pretrain_loss": pre_hist, "sft_loss": sft_hist,
        "seen": {"base": b_train, "instruct": i_train}, "heldout": {"base": b_test, "instruct": i_test},
        "seen_examples": {"base": b_rows, "instruct": i_rows},
        "heldout_examples": {"base": b_held, "instruct": i_held}}
    (output/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
    print("Saved:", output.resolve())


class Tests(unittest.TestCase):
    def setUp(self):
        self.tok = build_tokenizer()
        self.m = MiniLM(len(self.tok.vocab))
        self.x, self.y = make_examples(self.tok, self.m.context, SFT)

    def test_gradients_finite_difference(self):
        loss, grads = self.m.loss_and_grads(self.x[:5],self.y[:5])
        for name, p in self.m.p.items():
            idx = np.unravel_index(np.argmax(np.abs(grads[name])), p.shape)
            old = p[idx]
            p[idx] = old+1e-5
            a = self.m.loss_and_grads(self.x[:5],self.y[:5])[0]
            p[idx] = old-1e-5
            b = self.m.loss_and_grads(self.x[:5],self.y[:5])[0]
            p[idx] = old
            self.assertAlmostEqual((a-b)/2e-5,grads[name][idx],places=6)

    def test_mask_and_eos(self):
        for token in ("<pad>","<bos>","<user>","<assistant>"):
            self.assertNotIn(self.tok.ids[token],self.y)
        self.assertEqual(sum(self.y==self.tok.ids["<eos>"]),len(SFT))
        self.assertEqual(self.x[0,-1],self.tok.ids["<assistant>"])

    def test_learning(self):
        hist = self.m.train(self.x,self.y,100,.1)
        self.assertLess(hist[-1][1],hist[0][1])

    def test_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"model.npz"
            self.m.save(p,self.tok)
            loaded,t = MiniLM.load(p)
            np.testing.assert_array_equal(self.m.forward(self.x)[0],loaded.forward(self.x)[0])
            self.assertEqual(t.vocab,self.tok.vocab)

    def test_inference_no_updates(self):
        old = {k:v.copy() for k,v in self.m.p.items()}
        self.m.generate(self.tok,chat_prefix(SFT[0][0]))
        for k in old:
            np.testing.assert_array_equal(old[k],self.m.p[k])

    def test_vocab_and_holdout(self):
        self.assertTrue(all(self.tok.ids["<unk>"] not in self.tok.encode(q+" "+a) for q,a in SFT+HELDOUT))
        for q,_ in HELDOUT:
            self.assertNotIn(q,{p for p,_ in SFT})
            self.assertNotIn(q,CORPUS)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--test",action="store_true")
    p.add_argument("--output",default="checkpoints")
    p.add_argument("--pre-steps",type=int,default=1200)
    p.add_argument("--sft-steps",type=int,default=800)
    p.add_argument("--load")
    p.add_argument("--ask",default="how many leave days ?")
    args = p.parse_args()
    if args.test:
        unittest.main(argv=["lab"],verbosity=2)
    elif args.load:
        model, tok = MiniLM.load(args.load)
        print(model.generate(tok,chat_prefix(args.ask)))
    else:
        if min(args.pre_steps,args.sft_steps)<1:
            p.error("steps must be positive")
        run(args.output,args.pre_steps,args.sft_steps)
