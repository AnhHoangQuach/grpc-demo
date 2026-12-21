"""Part 02.1: offline byte-BPE, embedding/position demo, context budget.
Python 3.10+, standard library. Optional: pip install tiktoken.
"""
from collections import Counter
from dataclasses import dataclass
import argparse
import math
import random
import unittest


def merge_pair(ids, pair, new_id):
    out = []
    i = 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i+1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class MiniBPE:
    """Educational byte-level BPE; no pre-tokenizer or special tokens."""
    def __init__(self):
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.merges = []

    def train(self, corpus, num_merges=80):
        if self.merges:
            raise ValueError("Train a fresh MiniBPE instance")
        seqs = [list(s.encode("utf-8")) for s in corpus]
        for _ in range(num_merges):
            counts = Counter(p for seq in seqs for p in zip(seq, seq[1:]))
            if not counts:
                break
            pair, freq = min(counts.items(), key=lambda x: (-x[1], x[0]))
            if freq < 2:
                break
            new_id = len(self.vocab)
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
            self.merges.append((pair, new_id))
            seqs = [merge_pair(s, pair, new_id) for s in seqs]
        return self

    def encode(self, text):
        ids = list(text.encode("utf-8"))
        for pair, new_id in self.merges:
            ids = merge_pair(ids, pair, new_id)
        return ids

    def decode(self, ids):
        return b"".join(self.vocab[i] for i in ids).decode("utf-8")


def positional_encoding(position, d_model):
    if d_model <= 0 or d_model % 2:
        raise ValueError("d_model must be positive and even")
    return [
        (math.sin if i % 2 == 0 else math.cos)(
            position / (10000 ** (2 * (i // 2) / d_model))
        )
        for i in range(d_model)
    ]


def embedding_demo(ids, d_model=4):
    # Random, NOT learned. Same token ID always maps to same vector.
    table = {}
    for token in set(ids):
        rng = random.Random(token)
        table[token] = [rng.uniform(-1, 1) for _ in range(d_model)]
    return [
        (token, table[token], positional_encoding(pos, d_model),
         [x + y for x, y in zip(table[token], positional_encoding(pos, d_model))])
        for pos, token in enumerate(ids)
    ]


@dataclass(frozen=True)
class Budget:
    context_window: int
    output_reserve: int
    safety_margin: int
    overhead: int = 0

    def __post_init__(self):
        if self.context_window <= 0 or min(self.output_reserve, self.safety_margin, self.overhead) < 0:
            raise ValueError("Invalid budget")
        if self.input_limit < 0:
            raise ValueError("No room for input")

    @property
    def input_limit(self):
        return self.context_window - self.output_reserve - self.safety_margin - self.overhead

    def validate(self, prompt, encode):
        n = len(encode(prompt))
        if n > self.input_limit:
            raise ValueError(f"Context overflow: text={n}, text_limit={self.input_limit}")
        return n


def assemble(system, question, documents):
    return "\n\n".join([system, *documents, f"Question: {question}"])


def select_documents(system, question, ranked_docs, budget, encode):
    # Caller supplies ranked and authorized whole documents. Do not truncate
    # question/system. Recount entire final serialization after each addition.
    selected = []
    budget.validate(assemble(system, question, []), encode)
    for doc in ranked_docs:
        candidate = [*selected, doc]
        try:
            budget.validate(assemble(system, question, candidate), encode)
        except ValueError:
            continue
        selected = candidate
    final = assemble(system, question, selected)
    return final, selected, budget.validate(final, encode)


CORPUS = [
    "AI Engineering is useful.",
    "System design is critical.",
    "Engineering helps system design.",
    "Thiết kế hệ thống rất quan trọng.",
    "Nhân viên được nghỉ phép hằng năm.",
    "Chính sách nghỉ phép của nhân viên.",
    "Hệ thống AI hỗ trợ nhân viên.",
] * 4


def demo(use_tiktoken=None):
    bpe = MiniBPE().train(CORPUS)
    print(f"MiniBPE vocabulary={len(bpe.vocab)}; merges={len(bpe.merges)}")
    print("Toy tokenizer only; not a production model tokenizer.")
    for s in ["AI Engineering", "System design is critical", "Thiết kế hệ thống là yếu tố then chốt", "Xin chào 🌍"]:
        ids = bpe.encode(s)
        assert bpe.decode(ids) == s
        print(f"{s!r}: chars={len(s)}, bytes={len(s.encode())}, tokens={len(ids)}")
        print("  IDs:", ids)
        print("  Pieces:", [bpe.vocab[i].decode("utf-8", errors="backslashreplace") for i in ids])
    print("\nRepeated token at different positions (random teaching vectors):")
    for position, row in enumerate(embedding_demo([65, 65])):
        print(position, "ID=", row[0], "embedding=", [round(x, 3) for x in row[1]],
              "with_position=", [round(x, 3) for x in row[3]])

    encode = bpe.encode
    if use_tiktoken:
        import tiktoken
        enc = tiktoken.get_encoding(use_tiktoken)
        encode = enc.encode_ordinary
        print(f"\nActual tokenizer encoding: {use_tiktoken}")
        for s in ["System design is critical", "Thiết kế hệ thống là yếu tố then chốt"]:
            print(repr(s), "tokens=", len(encode(s)), "IDs=", encode(s))
    system = "Answer ONLY from the supplied policy. If missing, say unknown."
    question = "Nhân viên được nghỉ phép bao nhiêu ngày?"
    docs = [
        "# Leave policy\nNhân viên được nghỉ phép 12 ngày mỗi năm.",
        "# VPN policy\nVPN access requires approval. " * 25,
        "# Travel policy\nTravel requests require manager approval. " * 25,
    ]
    budget = Budget(512, 128, 32, 16)
    all_prompt = assemble(system, question, docs)
    before = len(encode(all_prompt))
    print(f"\nContext={budget.context_window}; output reserve={budget.output_reserve}; "
          f"safety={budget.safety_margin}; illustrative overhead={budget.overhead}; text limit={budget.input_limit}")
    try:
        budget.validate(all_prompt, encode)
        print("Full context fits.")
    except ValueError as exc:
        print("BLOCK:", exc)
    # Documents are already ranked here for the question; no retrieval algorithm.
    prompt, kept, after = select_documents(system, question, docs, budget, encode)
    print(f"Selected {len(kept)}/{len(docs)} documents; text tokens {before} -> {after}")
    print(f"Text token reduction: {100*(1-after/before):.1f}%")
    print("Illustrative input price $1/M text tokens: "
          f"${before/1e6:.6f} -> ${after/1e6:.6f}")
    print("Final prompt:\n" + prompt)
    print("No LLM call. For production count exact provider messages/tools and usage.")


class LabTests(unittest.TestCase):
    def setUp(self):
        self.bpe = MiniBPE().train(CORPUS)

    def test_roundtrip(self):
        for s in ["", "Xin chào 🌍", "AI Engineering", "未知"]:
            self.assertEqual(self.bpe.decode(self.bpe.encode(s)), s)

    def test_merges(self):
        self.assertEqual(len(MiniBPE().train(["abab"]*3, 1).encode("abab")), 2)

    def test_position(self):
        a, b = embedding_demo([65, 65])
        self.assertEqual(a[1], b[1])
        self.assertNotEqual(a[3], b[3])

    def test_budget(self):
        budget = Budget(20, 5, 2, 3)
        self.assertEqual(budget.validate("1234567890", list), 10)
        with self.assertRaises(ValueError):
            budget.validate("12345678901", list)

    def test_select(self):
        budget = Budget(100, 10, 5)
        prompt, docs, count = select_documents("sys", "q", ["policy", "x"*200], budget, list)
        self.assertEqual(docs, ["policy"])
        self.assertEqual(count, len(prompt))
        self.assertIn("Question: q", prompt)

    def test_system_and_question_cannot_fit(self):
        with self.assertRaises(ValueError):
            select_documents("s"*100, "q", [], Budget(50,10,5), list)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--tiktoken", metavar="ENCODING", help="Optional installed tiktoken encoding")
    args = parser.parse_args()
    if args.test:
        unittest.main(argv=["lab"], verbosity=2)
    else:
        demo(args.tiktoken)
