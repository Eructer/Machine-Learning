"""Numerical gradient checks and batching/padding checks for the transformer.

Run from the folder that contains src/:   python3 -m src.transformers.test_transformer
"""
import json
import os
import tempfile

import numpy as np

from src.transformers.transformer import Transformer, TransformerConfig
from src.transformers.transformer_base import (
    Decoder,
    Encoder,
    FeedForward,
    LayerNorm,
    MultiHeadAttention,
)

np.random.seed(0)
rng = np.random.default_rng(0)
EPS = 1e-6


def num_grad(f, arr):
    """Central-difference gradient of scalar f() w.r.t. arr (modified in place)."""
    g = np.zeros_like(arr)
    it = np.nditer(arr, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = arr[i]
        arr[i] = old + EPS
        hi = f()
        arr[i] = old - EPS
        lo = f()
        arr[i] = old
        g[i] = (hi - lo) / (2 * EPS)
    return g


def rel_err(a, b):
    return np.max(np.abs(a - b)) / (np.max(np.abs(a)) + np.max(np.abs(b)) + 1e-12)


def check(name, a, b, tol=1e-5):
    e = rel_err(a, b)
    print(f"  {'ok  ' if e < tol else 'FAIL'} {name}: rel err {e:.2e}")
    assert e < tol, name


B, d_model, heads = 3, 8, 2

print("LayerNorm (batch of 3 sequences)")
ln = LayerNorm(d_model)
ln.gamma = rng.normal(size=d_model)
ln.beta = rng.normal(size=d_model)
x = rng.normal(size=(B, 5, d_model))
R = rng.normal(size=(B, 5, d_model))
loss = lambda: np.sum(ln.forward(x) * R)
ln.forward(x)
check("dx", ln.backward(R, learning_rate=0.0), num_grad(loss, x))

print("FeedForward (batch of 3 sequences)")
ffn = FeedForward(d_model)
x = rng.normal(size=(B, 5, d_model))
R = rng.normal(size=(B, 5, d_model))
loss = lambda: np.sum(ffn.forward(x) * R)
ffn.forward(x)
check("dx", ffn.backward(R, 0.0), num_grad(loss, x))

print("MultiHeadAttention (self-attention, causal + padding mask)")
att = MultiHeadAttention(heads, d_model, rng)
x = rng.normal(size=(B, 5, d_model))
R = rng.normal(size=(B, 5, d_model))
ids = np.array([[4, 4, 4, 4, 4], [4, 4, 4, 0, 0], [4, 4, 0, 0, 0]])  # 0 = padding
mask = MultiHeadAttention.causal_mask(5) + MultiHeadAttention.padding_mask(ids, 0)
loss = lambda: np.sum(att.forward(x, mask=mask) * R)
att.forward(x, mask=mask)
d_q, d_kv = att.backward(R, 0.0)
check("dx", d_q + d_kv, num_grad(loss, x))
for w in ("w_q", "w_k", "w_v", "w_o"):
    check(w, att.grads[w], num_grad(loss, getattr(att, w)))
base = att.forward(x, mask=MultiHeadAttention.causal_mask(5))
x2 = x.copy()
x2[:, 4] += 1.0
assert np.allclose(att.forward(x2, mask=MultiHeadAttention.causal_mask(5))[:, :4], base[:, :4])
print("  ok   causal: later tokens do not affect earlier outputs")

print("MultiHeadAttention (cross-attention, different lengths, source padding)")
xq = rng.normal(size=(B, 3, d_model))
xkv = rng.normal(size=(B, 6, d_model))
R = rng.normal(size=(B, 3, d_model))
src_ids = np.array([[4] * 6, [4] * 4 + [0, 0], [4] * 2 + [0] * 4])
cmask = MultiHeadAttention.padding_mask(src_ids, 0)
loss = lambda: np.sum(att.forward(xq, xkv, mask=cmask) * R)
att.forward(xq, xkv, mask=cmask)
d_q, d_kv = att.backward(R, 0.0)
check("d_x_q", d_q, num_grad(loss, xq))
check("d_x_kv", d_kv, num_grad(loss, xkv))
assert np.allclose(d_kv[1, 4:], 0) and np.allclose(d_kv[2, 2:], 0)
print("  ok   padded source positions get zero gradient")

print("Encoder")
enc = Encoder(heads, d_model, rng)
x = rng.normal(size=(B, 5, d_model))
R = rng.normal(size=(B, 5, d_model))
emask = MultiHeadAttention.padding_mask(ids, 0)
loss = lambda: np.sum(enc.forward(x, mask=emask) * R)
enc.forward(x, mask=emask)
check("dx", enc.backward(R, 0.0), num_grad(loss, x), tol=1e-4)

print("Decoder (target len 4, source len 6)")
dec = Decoder(heads, d_model, rng)
x = rng.normal(size=(B, 4, d_model))
e = rng.normal(size=(B, 6, d_model))
R = rng.normal(size=(B, 4, d_model))
loss = lambda: np.sum(dec.forward(x, e, cmask) * R)
dec.forward(x, e, cmask)
d_x, d_e = dec.backward(R, 0.0)
check("d_x", d_x, num_grad(loss, x), tol=1e-4)
check("d_enc_out", d_e, num_grad(loss, e), tol=1e-4)
for w in ("w_q", "w_k", "w_v", "w_o"):
    check(f"self_attention.{w}", dec.self_attention.grads[w], num_grad(loss, getattr(dec.self_attention, w)), tol=1e-4)
    check(f"cross_attention.{w}", dec.cross_attention.grads[w], num_grad(loss, getattr(dec.cross_attention, w)), tol=1e-4)

print("Full Transformer on a padded batch: embedding gradients through the whole model")
cfg = TransformerConfig(src_vocab_size=9, tgt_vocab_size=8, d_model=8, num_heads=2,
                        num_encoders=2, num_decoders=2, max_len=16, pad_id=0, seed=1)
model = Transformer(cfg)
src = np.array([[3, 1, 4, 1, 5], [2, 6, 5, 0, 0], [7, 3, 0, 0, 0]])
tgt_in = np.array([[1, 2, 3, 4], [1, 5, 6, 0], [1, 2, 0, 0]])
tgt_out = np.array([[2, 3, 4, 7], [5, 6, 7, 0], [2, 7, 0, 0]])
loss = lambda: model.loss(model.forward(src, tgt_in), tgt_out)
model.forward(src, tgt_in)
model.backward(tgt_out, 0.0)
check("src_embedding", model.src_embedding.grad, num_grad(loss, model.src_embedding.weights), tol=1e-4)
check("tgt_embedding", model.tgt_embedding.grad, num_grad(loss, model.tgt_embedding.weights), tol=1e-4)
assert np.allclose(model.src_embedding.grad[0], 0) and np.allclose(model.tgt_embedding.grad[0], 0)
print("  ok   the padding token receives no gradient")

print("Padding never changes the result")
# Each sequence alone (no padding) vs the same sequence inside the padded batch
for b in range(3):
    n_src = int((src[b] != 0).sum())
    n_tgt = int((tgt_in[b] != 0).sum())
    alone = model.forward(src[b:b + 1, :n_src], tgt_in[b:b + 1, :n_tgt])[0]
    batched = model.forward(src, tgt_in)[b, :n_tgt]
    assert np.allclose(alone, batched), f"sequence {b} differs when padded"
print("  ok   outputs for real tokens are identical alone and inside a padded batch")

batched_ids = model.generate(src, sos_id=1, eos_id=7, max_len=8)
for b in range(3):
    n_src = int((src[b] != 0).sum())
    assert batched_ids[b] == model.generate(src[b, :n_src], sos_id=1, eos_id=7, max_len=8)
print("  ok   batched generation matches one-at-a-time generation")

print("Loss ignores padding")
probs = model.forward(src, tgt_in)
manual = []
for b in range(3):
    for t in range(4):
        if tgt_out[b, t] != 0:
            manual.append(-np.log(probs[b, t, tgt_out[b, t]]))
assert abs(model.loss(probs, tgt_out) - np.mean(manual)) < 1e-12
print("  ok   loss is the mean over real target tokens only")

print("Save and load")
before = model.forward(src, tgt_in).copy()
with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, "m.npz")
    model.save(path)
    assert np.allclose(Transformer.load(path).forward(src, tgt_in), before)
print("  ok   save/load reproduces the same outputs")

print("Tokenizers: byte-level BPE keeps code exactly")
from src.transformers.preprocessing import ByteBPETokenizer, Seq2SeqDataset, Vocab
from src.transformers.preprocessing.Tokenizer import tokenizer_from_dict

sample_code = (
    'def add(a, b):\n    """Return the sum."""\n    total = a + b\n'
    '    if total > 10:\n        return total  # caf\u00e9 \u4e2d\n    return total\n'
)
byte_tok = ByteBPETokenizer.train([sample_code] * 20, 80)
ids = byte_tok.tokenize(sample_code)
assert len(ids) < len(sample_code.encode("utf-8")), "merges should shorten the sequence"
for text in ["", " ", "\n\n\t x", "\u00e9\u4e2d\U0001F600", "zzz_Qq9 ~!@", "a\r\nb", sample_code]:
    assert byte_tok.detokenize(byte_tok.tokenize(text)) == text, repr(text)
assert tokenizer_from_dict(byte_tok.to_dict()).tokenize(sample_code) == ids
code_vocab = Vocab.build([sample_code], tokenizer=byte_tok)
assert code_vocab.unknown_tokens("never seen before: ZXQ_9 {}[]") == [], "byte BPE must never need <unk>"
assert code_vocab.decode(code_vocab.encode(sample_code)) == sample_code
print("  ok   round trip is exact (whitespace, case, non-ASCII), no <unk>, save/load keeps merges")

print("Dataset: JSONL with multi-line code")
with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, "t.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for i in range(6):
            f.write(json.dumps({"src": f"def f{i}(x):\n    \"\"\"Return x.\"\"\"\n", "tgt": "    return x\n"}) + "\n")
    ds = Seq2SeqDataset.from_file(path, tokenizer="byte_bpe", bpe_merges=30, shared_vocab=True)
    src, tgt_in, tgt_out = next(ds.batches(3, shuffle=False))
    assert ds.src_vocab.decode(src[0]) == 'def f0(x):\n    """Return x."""\n'
    assert ds.tgt_vocab.decode(tgt_out[0]) == "    return x\n"
print("  ok   newlines and indentation survive the dataset")

print("Code evaluation: the sandboxed runner classifies programs correctly")
from src.transformers.evaluate_code import run_tests

add_tests = {"name": "add", "cases": [[[2, 3], 5], [[-1, 1], 0]]}
add_head = 'def add(a, b):\n    """Add."""\n'
expected_category = {
    "pass": add_head + "    return a + b\n",
    "wrong": add_head + "    return a - b\n",
    "syntax": add_head + "    return a +\n",
    "runtime": add_head + "    return a + undefined_name\n",
    "missing_function": "def other(a, b):\n    return a + b\n",
    "timeout": add_head + "    while True:\n        pass\n",
}
for category, program in expected_category.items():
    got = run_tests(program, add_tests, timeout=2)
    assert got == category, (category, got)
assert run_tests("def f(x):\n    return 1\n", {"name": "f", "cases": [[[1], True]]}) == "wrong", "1 is not True"
printing = add_head + "    print('pass')\n    return a + b\n"
assert run_tests(printing, add_tests) == "pass", "output printed by generated code must not matter"
print("  ok   pass / wrong / syntax / runtime / missing function / timeout, type strictness")

print("Code tasks: every generated reference body passes its own tests")
import random
import importlib.util
spec = importlib.util.spec_from_file_location("generate_code_tasks", os.path.join(os.path.dirname(__file__), "..", "data", "generate_code_tasks.py"))
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)
gen_rng = random.Random(1)
for held_out in (False, True):
    for task in gen.TASKS:
        for _ in range(10):
            ex = gen.make_example(gen_rng, held_out, task)
            assert gen.passes_own_tests(ex), ex
            assert run_tests(ex["src"] + ex["tgt"], ex["tests"]) == "pass", ex
print(f"  ok   {len(gen.TASKS)} task families x training and held-out identifiers")

print("End to end: model learns a tiny copy-and-shift task")
cfg = TransformerConfig(src_vocab_size=12, tgt_vocab_size=12, d_model=16, num_heads=2,
                        num_encoders=1, num_decoders=1, max_len=12, seed=0)
model = Transformer(cfg)
task_rng = np.random.default_rng(0)


def make_batch(n=16):
    lengths = task_rng.integers(2, 6, size=n)
    src = np.zeros((n, 5), dtype=int)
    tgt_in = np.zeros((n, 6), dtype=int)
    tgt_out = np.zeros((n, 6), dtype=int)
    for i, L in enumerate(lengths):
        seq = task_rng.integers(4, 12, size=L)
        src[i, :L] = seq
        tgt_in[i, 0] = 1
        tgt_in[i, 1:L + 1] = seq
        tgt_out[i, :L] = seq
        tgt_out[i, L] = 2
    return src, tgt_in, tgt_out


first = None
for step in range(400):
    s, ti, to = make_batch()
    l = model.loss(model.forward(s, ti), to)
    first = l if first is None else first
    model.backward(to, 3e-3)
print(f"  loss {first:.3f} -> {l:.3f}")
assert l < first * 0.3, "loss did not decrease"
print("all checks passed")
