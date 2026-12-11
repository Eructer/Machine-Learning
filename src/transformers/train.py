"""Train the transformer on a source/target file (.tsv, or .jsonl with "src" and "tgt" fields).

Run from the folder that contains src/:

    python3 -m src.transformers.train --data src/data/pairs.tsv --epochs 10 --out src/models/seq2seq

Note: the "exact match" column compares against ONE reference continuation, so it
is only meaningful when each prompt has a single correct answer (pairs.tsv,
stories_pairs.tsv). For data with many valid continuations (varied_stories_pairs.tsv)
use `python3 -m src.transformers.evaluate_generation` instead.

The model (transformer.py), the data handling (preprocessing/) and this
training loop are independent: change the model's shape with the flags below
without touching the data code, or swap in a different dataset without
touching the model.
"""
import argparse
import os
import time

import numpy as np

from .preprocessing import Seq2SeqDataset
from .transformer import Transformer, TransformerConfig


def strip(ids, pad_id: int, eos_id: int) -> list:
    """Reference ids up to the first <eos>/<pad>, for comparing with model.generate output."""
    out = []
    for t in ids:
        if t == eos_id or t == pad_id:
            break
        out.append(int(t))
    return out


def evaluate(model: Transformer, dataset: Seq2SeqDataset, batch_size: int = 64):
    """Returns (loss, next-token accuracy with teacher forcing, exact-match rate of greedy output)."""
    tgt_vocab = dataset.tgt_vocab
    total_loss, correct, tokens = 0.0, 0, 0
    exact, seen = 0, 0

    for src, tgt_in, tgt_out in dataset.batches(batch_size, shuffle=False):
        probs = model.forward(src, tgt_in)
        real = tgt_out != tgt_vocab.pad_id
        n = int(real.sum())
        total_loss += model.loss(probs, tgt_out) * n
        correct += int(np.sum((np.argmax(probs, axis=-1) == tgt_out) & real))
        tokens += n

        preds = model.generate(src, tgt_vocab.sos_id, tgt_vocab.eos_id, max_len=tgt_out.shape[1] + 5)
        for pred, ref in zip(preds, tgt_out):
            exact += int(pred == strip(ref, tgt_vocab.pad_id, tgt_vocab.eos_id))
            seen += 1

    return total_loss / tokens, correct / tokens, exact / seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="src/data/pairs.tsv")
    ap.add_argument("--out", default="src/models/seq2seq", help="output prefix (no extension)")
    ap.add_argument("--shared-vocab", action="store_true",
                    help="one vocabulary for source and target (same-language tasks like continuing a story)")
    ap.add_argument("--tokenizer", choices=["word", "bpe", "byte_bpe"], default="word",
                    help="word: one token per word. bpe: learned subword pieces (copes with unseen words). "
                         "byte_bpe: subwords over raw bytes, keeps case/whitespace (for source code)")
    ap.add_argument("--bpe-merges", type=int, default=300, help="number of BPE merges (only with --tokenizer bpe/byte_bpe)")
    ap.add_argument("--limit", type=int, default=None, help="only read the first N pairs")
    ap.add_argument("--val-fraction", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--d-model", type=int, default=32)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--encoders", type=int, default=2)
    ap.add_argument("--decoders", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    # ---- data (no model involved)
    dataset = Seq2SeqDataset.from_file(args.data, limit=args.limit, max_len=args.max_len,
                                      shared_vocab=args.shared_vocab, tokenizer=args.tokenizer,
                                      bpe_merges=args.bpe_merges)
    train, val = dataset.split(args.val_fraction, seed=args.seed)
    print(f"{len(train)} train / {len(val)} val pairs | "
          f"vocab: source {len(dataset.src_vocab)}, target {len(dataset.tgt_vocab)}")

    # ---- model (no data involved, only the vocabulary sizes)
    config = TransformerConfig(
        src_vocab_size=len(dataset.src_vocab),
        tgt_vocab_size=len(dataset.tgt_vocab),
        d_model=args.d_model,
        num_heads=args.heads,
        num_encoders=args.encoders,
        num_decoders=args.decoders,
        max_len=args.max_len,
        pad_id=dataset.tgt_vocab.pad_id,
        seed=args.seed,
    )
    assert dataset.src_vocab.pad_id == dataset.tgt_vocab.pad_id, "source and target must share the pad id"
    model = Transformer(config)
    print(f"{model.num_parameters():,} parameters")

    # ---- training loop
    rng = np.random.default_rng(args.seed)
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        running, steps = 0.0, 0
        n_batches = -(-len(train) // args.batch_size)
        for src, tgt_in, tgt_out in train.batches(args.batch_size, shuffle=True, rng=rng):
            probs = model.forward(src, tgt_in)
            running += model.loss(probs, tgt_out)
            steps += 1
            model.backward(tgt_out, args.lr)
            if steps % 50 == 0:
                print(f"  epoch {epoch}: {steps}/{n_batches} batches, train loss {running / steps:.4f}", end="\r")

        val_loss, val_acc, val_exact = evaluate(model, val)
        print(f"epoch {epoch}: train loss {running / steps:.4f} | val loss {val_loss:.4f} "
              f"token acc {val_acc:.3f} exact match {val_exact:.3f} | {time.time() - start:.0f}s")

    # ---- samples and saving
    print("\nSamples (source -> prediction | reference):")
    src, _, tgt_out = next(val.batches(5, shuffle=False))
    preds = model.generate(src, dataset.tgt_vocab.sos_id, dataset.tgt_vocab.eos_id)
    for s_ids, pred, ref in zip(src, preds, tgt_out):
        print(f"  {dataset.src_vocab.decode(s_ids)} -> {dataset.tgt_vocab.decode(pred)} | "
              f"{dataset.tgt_vocab.decode(ref)}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    model.save(args.out + ".npz")
    dataset.src_vocab.save(args.out + "_src_vocab.json")
    dataset.tgt_vocab.save(args.out + "_tgt_vocab.json")
    print(f"\nSaved {args.out}.npz and vocab files")


if __name__ == "__main__":
    main()
