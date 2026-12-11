"""Continue a text prompt with a trained model.

Run from the folder that contains src/:

    python3 -m src.transformers.generate --model src/models/stories --prompt "mara had a red key . one day mara lost the key near the barn ."
    python3 -m src.transformers.generate --model src/models/stories --prompt "..." --temperature 1.0 --num-samples 5

--model is the prefix used by train.py's --out (it loads <prefix>.npz,
<prefix>_src_vocab.json and <prefix>_tgt_vocab.json).

By default the most likely continuation is returned (always the same). With
--temperature above 0 it samples, so repeated runs give different continuations.
"""
import argparse

import numpy as np

from .preprocessing import Vocab
from .transformer import Transformer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--max-len", type=int, default=None, help="longest continuation to generate (tokens)")
    ap.add_argument("--temperature", type=float, default=0.0, help="0 = most likely; 1.0 = sample from the model")
    ap.add_argument("--top-k", type=int, default=None, help="when sampling, only the k most likely tokens")
    ap.add_argument("--num-samples", type=int, default=1)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    model = Transformer.load(args.model + ".npz")
    src_vocab = Vocab.load(args.model + "_src_vocab.json")
    tgt_vocab = Vocab.load(args.model + "_tgt_vocab.json")

    unknown = src_vocab.unknown_tokens(args.prompt)
    if unknown:
        print(f"(pieces not in the vocabulary, treated as <unk>: {', '.join(unknown)})")

    src = np.tile(np.array(src_vocab.encode(args.prompt)), (args.num_samples, 1))
    rng = np.random.default_rng(args.seed)
    outputs = model.generate(src, tgt_vocab.sos_id, tgt_vocab.eos_id, max_len=args.max_len,
                             temperature=args.temperature, top_k=args.top_k, rng=rng)
    for ids in outputs:
        print(args.prompt, tgt_vocab.decode(ids))


if __name__ == "__main__":
    main()
