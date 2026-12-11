import json

import numpy as np

from .Tokenizer import BPETokenizer, ByteBPETokenizer, WordTokenizer
from .Vocab import Vocab


class Seq2SeqDataset:
    """
    Parallel source/target sentences turned into id arrays.

    Items are stored one sequence at a time; batches() pads them into arrays.
    Each item is (src_ids, tgt_in_ids, tgt_out_ids):
        src_ids     : source tokens
        tgt_in_ids  : <sos> + target tokens   (decoder input)
        tgt_out_ids : target tokens + <eos>   (what the decoder must predict)

    The dataset knows nothing about the model: it only needs the two vocabularies.
    """

    def __init__(self, pairs: list, src_vocab: Vocab, tgt_vocab: Vocab, max_len: int = None):
        """pairs: list of (source_sentence, target_sentence) strings."""
        self.pairs = list(pairs)
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab

        self.items = []
        for src, tgt in self.pairs:
            s = src_vocab.encode(src)
            t_in = tgt_vocab.encode(tgt, add_sos=True)
            t_out = tgt_vocab.encode(tgt, add_eos=True)
            # t_in and t_out have the same length: len(tgt) + 1
            if max_len is not None and (len(s) > max_len or len(t_in) > max_len):
                continue
            self.items.append((np.array(s), np.array(t_in), np.array(t_out)))

    @staticmethod
    def read_tsv(path: str, limit: int = None) -> list:
        pairs = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line:
                    continue
                src, tgt = line.split("\t")
                pairs.append((src, tgt))
                if limit is not None and len(pairs) >= limit:
                    break
        return pairs

    @staticmethod
    def read_jsonl(path: str, limit: int = None, src_key: str = "src", tgt_key: str = "tgt") -> list:
        """
        One JSON object per line, with the source and target texts under
        `src_key` / `tgt_key`. Unlike TSV, the texts may contain tabs and
        newlines, which source code needs.
        """
        pairs = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                pairs.append((rec[src_key], rec[tgt_key]))
                if limit is not None and len(pairs) >= limit:
                    break
        return pairs

    @classmethod
    def from_tsv(cls, path: str, limit: int = None, **kwargs) -> "Seq2SeqDataset":
        """Read a tab-separated file, then build vocabularies; see from_pairs for the options."""
        return cls.from_pairs(cls.read_tsv(path, limit), **kwargs)

    @classmethod
    def from_jsonl(cls, path: str, limit: int = None, src_key: str = "src", tgt_key: str = "tgt",
                   **kwargs) -> "Seq2SeqDataset":
        """Read a JSON-lines file, then build vocabularies; see from_pairs for the options."""
        return cls.from_pairs(cls.read_jsonl(path, limit, src_key, tgt_key), **kwargs)

    @classmethod
    def from_file(cls, path: str, limit: int = None, **kwargs) -> "Seq2SeqDataset":
        """from_jsonl for .jsonl files, from_tsv for anything else."""
        loader = cls.from_jsonl if path.endswith(".jsonl") else cls.from_tsv
        return loader(path, limit, **kwargs)

    @classmethod
    def from_pairs(cls, pairs: list, src_vocab: Vocab = None, tgt_vocab: Vocab = None,
                   max_len: int = None, shared_vocab: bool = False,
                   tokenizer: str = "word", bpe_merges: int = 300) -> "Seq2SeqDataset":
        """
        Build vocabularies from `pairs` unless existing ones are given.

        shared_vocab: use one vocabulary built from both columns for source and
        target. Use it when both sides are the same language (continuing a
        text, answering a question) rather than a translation.

        tokenizer: "word" (one token per word), "bpe" (subword pieces learned
        from the data, `bpe_merges` of them) or "byte_bpe" (the same on raw
        bytes, which keeps case, spaces and newlines; for source code). With
        either BPE, text never seen in training is split into known pieces
        instead of becoming <unk>.
        """
        if tokenizer not in ("word", "bpe", "byte_bpe"):
            raise ValueError("tokenizer must be 'word', 'bpe' or 'byte_bpe'")

        def make_vocab(texts):
            texts = list(texts)
            if tokenizer == "bpe":
                tok = BPETokenizer.train(texts, bpe_merges)
            elif tokenizer == "byte_bpe":
                tok = ByteBPETokenizer.train(texts, bpe_merges)
            else:
                tok = WordTokenizer()
            return Vocab.build(texts, tokenizer=tok)

        if shared_vocab and src_vocab is None and tgt_vocab is None:
            src_vocab = tgt_vocab = make_vocab(text for pair in pairs for text in pair)
        if src_vocab is None:
            src_vocab = make_vocab(s for s, _ in pairs)
        if tgt_vocab is None:
            tgt_vocab = make_vocab(t for _, t in pairs)
        return cls(pairs, src_vocab, tgt_vocab, max_len)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        return self.items[i]

    def split(self, val_fraction: float = 0.1, seed: int = 0):
        """Returns (train, val) datasets sharing this dataset's vocabularies."""
        order = np.random.default_rng(seed).permutation(len(self.items))
        n_val = int(len(order) * val_fraction)
        val_idx, train_idx = order[:n_val], order[n_val:]
        return self._subset(train_idx), self._subset(val_idx)

    def batches(self, batch_size: int, shuffle: bool = True, rng: np.random.Generator = None,
                bucket: bool = None):
        """
        Yields (src, tgt_in, tgt_out) as 2D int arrays of shape (batch, length),
        with shorter sequences padded on the right with the vocabulary's <pad> id.

        shuffle : randomize the order of examples and of batches each call.
        bucket  : group examples of similar length so batches need little
                  padding (default: on when shuffling). Examples are still
                  mixed: they are only sorted inside large random chunks.
        """
        if bucket is None:
            bucket = shuffle
        rng = rng if rng is not None else np.random.default_rng()

        order = np.arange(len(self.items))
        if shuffle:
            rng.shuffle(order)
        if bucket:
            chunk = batch_size * 50
            order = np.concatenate([
                sorted(order[i:i + chunk], key=lambda j: len(self.items[j][0]) + len(self.items[j][1]))
                for i in range(0, len(order), chunk)
            ]).astype(int)

        groups = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
        if shuffle:
            rng.shuffle(groups)
        for group in groups:
            yield self._collate(group)

    def _collate(self, indices):
        src = self._pad([self.items[i][0] for i in indices], self.src_vocab.pad_id)
        tgt_in = self._pad([self.items[i][1] for i in indices], self.tgt_vocab.pad_id)
        tgt_out = self._pad([self.items[i][2] for i in indices], self.tgt_vocab.pad_id)
        return src, tgt_in, tgt_out

    @staticmethod
    def _pad(sequences, pad_id: int) -> np.ndarray:
        out = np.full((len(sequences), max(len(s) for s in sequences)), pad_id, dtype=int)
        for row, seq in zip(out, sequences):
            row[: len(seq)] = seq
        return out

    def _subset(self, indices) -> "Seq2SeqDataset":
        sub = object.__new__(Seq2SeqDataset)
        sub.src_vocab, sub.tgt_vocab = self.src_vocab, self.tgt_vocab
        sub.pairs = [self.pairs[i] for i in indices] if len(self.pairs) == len(self.items) else []
        sub.items = [self.items[i] for i in indices]
        return sub
