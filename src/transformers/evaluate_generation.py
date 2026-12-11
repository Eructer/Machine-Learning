"""Evaluate a trained model on prompts that have MANY valid continuations.

Exact match can't be used when several continuations are correct, so each
prompt in the evaluation file comes with the complete list of valid ones
(see data/generate_varied_stories.py). Run from the folder that contains src/:

    python3 -m src.transformers.evaluate_generation --model src/models/varied_bpe --eval src/data/varied_eval_unseen.jsonl

Reported for greedy decoding (temperature 0) and for sampling:
  valid        share of generated continuations that are in the valid list
  foreign      share containing a word that is not in the prompt or in any
               valid continuation (an invented or swapped name/object)
  distinct     (sampling only) average number of different continuations among
               the samples drawn for one prompt, out of --samples
"""
import argparse
import json

import numpy as np

from .preprocessing import Vocab
from .transformer import Transformer


def load_eval(path: str, limit: int = None) -> list:
    with open(path, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    return records[:limit] if limit else records


def pad_batch(id_lists: list, pad_id: int) -> np.ndarray:
    out = np.full((len(id_lists), max(len(x) for x in id_lists)), pad_id, dtype=int)
    for row, ids in zip(out, id_lists):
        row[: len(ids)] = ids
    return out


def generate_for(model, src_vocab, tgt_vocab, prompts, samples, temperature, top_k, rng, batch_size=40):
    """Returns, for each prompt, a list of `samples` decoded continuations."""
    results = []
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start:start + batch_size]
        id_lists = [src_vocab.encode(p) for p in chunk for _ in range(samples)]
        src = pad_batch(id_lists, src_vocab.pad_id)
        outputs = model.generate(src, tgt_vocab.sos_id, tgt_vocab.eos_id,
                                 temperature=temperature, top_k=top_k, rng=rng)
        texts = [tgt_vocab.decode(ids) for ids in outputs]
        for i in range(len(chunk)):
            results.append(texts[i * samples:(i + 1) * samples])
    return results


def score(records: list, generated: list) -> dict:
    n_out = valid = foreign = distinct = 0
    for rec, outs in zip(records, generated):
        valid_set = set(rec["valid"])
        known_words = set(rec["source"].split())
        for v in rec["valid"]:
            known_words.update(v.split())
        for text in outs:
            n_out += 1
            valid += text in valid_set
            foreign += any(w not in known_words for w in text.split())
        distinct += len(set(outs))
    return {
        "valid": valid / n_out,
        "foreign": foreign / n_out,
        "distinct": distinct / len(records),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="prefix used by train.py --out")
    ap.add_argument("--eval", required=True, help="a varied_eval_*.jsonl file")
    ap.add_argument("--limit", type=int, default=None, help="only the first N prompts")
    ap.add_argument("--samples", type=int, default=8, help="continuations sampled per prompt")
    ap.add_argument("--temperature", type=float, default=1.0, help="temperature for the sampling run")
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    model = Transformer.load(args.model + ".npz")
    src_vocab = Vocab.load(args.model + "_src_vocab.json")
    tgt_vocab = Vocab.load(args.model + "_tgt_vocab.json")
    records = load_eval(args.eval, args.limit)
    prompts = [r["source"] for r in records]
    rng = np.random.default_rng(args.seed)

    with_unknown = sum(bool(src_vocab.unknown_tokens(p)) for p in prompts)
    print(f"{len(records)} prompts from {args.eval}")
    print(f"prompts containing a piece the model has no token for: {with_unknown} ({with_unknown / len(records):.0%})")

    greedy = score(records, generate_for(model, src_vocab, tgt_vocab, prompts, 1, 0.0, None, rng))
    print(f"\ngreedy:   valid {greedy['valid']:.1%} | foreign words {greedy['foreign']:.1%}")

    sampled = score(records, generate_for(model, src_vocab, tgt_vocab, prompts, args.samples,
                                          args.temperature, args.top_k, rng))
    print(f"sampling (T={args.temperature}, {args.samples} per prompt): valid {sampled['valid']:.1%} | "
          f"foreign words {sampled['foreign']:.1%} | distinct {sampled['distinct']:.1f} of {args.samples}")


if __name__ == "__main__":
    main()
