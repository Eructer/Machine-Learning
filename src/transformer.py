import json
from dataclasses import asdict, dataclass

import numpy as np

from .transformer_base import (
    Decoder,
    Encoder,
    MultiHeadAttention,
    OutputProjection,
    TokenEmbedding,
    positional_encoding,
)
from .transformer_base.Params import collect_params


@dataclass
class TransformerConfig:
    """Everything that defines the model's shape. Nothing about the data lives here."""

    src_vocab_size: int
    tgt_vocab_size: int
    d_model: int = 32
    num_heads: int = 4
    num_encoders: int = 2
    num_decoders: int = 2
    max_len: int = 64  # longest sequence the positional encoding is built for
    pad_id: int = 0    # id used to pad shorter sequences in a batch (source and target)
    seed: int = 0


class Transformer:
    """
    Encoder-decoder transformer for sequence-to-sequence tasks.

    Inputs are batches of token ids, shape (batch, seq_len), padded with
    config.pad_id. Padding is ignored everywhere: attention cannot look at it
    and the loss does not count it. Typical use:

        model = Transformer(TransformerConfig(src_vocab_size=54, tgt_vocab_size=54))

        probs = model.forward(src_ids, tgt_in_ids)       # (batch, tgt_len, tgt_vocab)
        loss = model.loss(probs, tgt_out_ids)
        model.backward(tgt_out_ids, learning_rate=1e-3)  # updates every weight

        ids = model.generate(src_ids, sos_id, eos_id)    # greedy decoding
    """

    def __init__(self, config: TransformerConfig):
        self.config = config
        c = config

        rng = np.random.default_rng(c.seed)
        # net_base.Layer draws from numpy's global generator, so seed that too
        np.random.seed(c.seed)

        self.src_embedding = TokenEmbedding(c.src_vocab_size, c.d_model, rng)
        self.tgt_embedding = TokenEmbedding(c.tgt_vocab_size, c.d_model, rng)
        self.positions = positional_encoding(c.max_len, c.d_model)

        self.encoders = [Encoder(c.num_heads, c.d_model, rng) for _ in range(c.num_encoders)]
        self.decoders = [Decoder(c.num_heads, c.d_model, rng) for _ in range(c.num_decoders)]

        # Output projection: d_model -> target vocabulary, softmax over tokens
        self.output = OutputProjection(c.d_model, c.tgt_vocab_size)

        self._probs = None

    # ------------------------------------------------------------------ forward

    def src_mask(self, src_ids: np.ndarray) -> np.ndarray:
        """(batch, 1, 1, src_len) mask hiding padded source positions."""
        return MultiHeadAttention.padding_mask(src_ids, self.config.pad_id)

    def encode(self, src_ids: np.ndarray, src_mask: np.ndarray = None) -> np.ndarray:
        """Source ids (batch, src_len) -> encoder output (batch, src_len, d_model)."""
        if src_mask is None:
            src_mask = self.src_mask(src_ids)
        h = self.src_embedding.forward(src_ids) + self._position(src_ids.shape[1])
        for encoder in self.encoders:
            h = encoder.forward(h, mask=src_mask)
        return h

    def decode(self, tgt_in_ids: np.ndarray, enc_out: np.ndarray, src_mask: np.ndarray = None) -> np.ndarray:
        """Decoder input ids + encoder output -> probabilities (batch, tgt_len, tgt_vocab)."""
        y = self.tgt_embedding.forward(tgt_in_ids) + self._position(tgt_in_ids.shape[1])
        for decoder in self.decoders:
            y = decoder.forward(y, enc_out, src_mask)
        self._probs = self.output.forward(y)
        return self._probs

    def forward(self, src_ids: np.ndarray, tgt_in_ids: np.ndarray) -> np.ndarray:
        src_mask = self.src_mask(src_ids)
        return self.decode(tgt_in_ids, self.encode(src_ids, src_mask), src_mask)

    __call__ = forward

    def loss(self, probs: np.ndarray, tgt_out_ids: np.ndarray) -> float:
        """Mean cross-entropy over the real (non-padding) target tokens in the batch."""
        real = tgt_out_ids != self.config.pad_id
        rows, cols = np.nonzero(real)
        picked = probs[rows, cols, tgt_out_ids[rows, cols]]
        return float(-np.mean(np.log(np.clip(picked, 1e-12, 1.0))))

    # ----------------------------------------------------------------- backward

    def backward(self, tgt_out_ids: np.ndarray, learning_rate: float) -> None:
        """
        Backpropagate the loss of the most recent forward() call and update
        every weight. Call it right after forward(), once per forward().
        """
        real = tgt_out_ids != self.config.pad_id
        rows, cols = np.nonzero(real)

        # Gradient of the mean cross-entropy w.r.t. the logits:
        # (probs - one_hot) / number_of_real_tokens, and 0 at padded positions
        d_logits = np.zeros_like(self._probs)
        d_logits[rows, cols] = self._probs[rows, cols]
        d_logits[rows, cols, tgt_out_ids[rows, cols]] -= 1.0
        d_logits /= len(rows)

        d_y = self.output.backward(d_logits, learning_rate)

        d_enc_out = 0.0
        for decoder in reversed(self.decoders):
            d_y, d_enc = decoder.backward(d_y, learning_rate)
            d_enc_out = d_enc_out + d_enc  # every decoder reads the same encoder output
        # Positional encodings are fixed, so the gradient passes through unchanged
        self.tgt_embedding.backward(d_y, learning_rate)

        d_h = d_enc_out
        for encoder in reversed(self.encoders):
            d_h = encoder.backward(d_h, learning_rate)
        self.src_embedding.backward(d_h, learning_rate)

    # --------------------------------------------------------------- generation

    def generate(self, src_ids, sos_id: int, eos_id: int, max_len: int = None,
                 temperature: float = 0.0, top_k: int = None, rng: np.random.Generator = None):
        """
        Generate a continuation token by token. src_ids is (batch, src_len), or a
        single 1D sequence. Returns a list of id lists without <sos>, <eos> or
        padding (one list for a 1D input, a list of lists for a batch).

        temperature : 0 picks the most likely token every time (greedy, always the
                      same output). Above 0 it samples: 1.0 follows the model's own
                      probabilities, lower is more conservative, higher is more random.
        top_k       : when sampling, only consider the k most likely tokens.
        rng         : numpy Generator for reproducible sampling.
        """
        src = np.asarray(src_ids)
        single = src.ndim == 1
        if single:
            src = src[None, :]

        pad_id = self.config.pad_id
        max_len = min(max_len or self.config.max_len, self.config.max_len)
        rng = rng if rng is not None else np.random.default_rng()

        src_mask = self.src_mask(src)
        enc_out = self.encode(src, src_mask)

        out = np.full((src.shape[0], 1), sos_id)
        finished = np.zeros(src.shape[0], dtype=bool)
        while out.shape[1] < max_len:
            probs = self.decode(out, enc_out, src_mask)
            next_ids = self._choose(probs[:, -1], temperature, top_k, rng)
            next_ids = np.where(finished, pad_id, next_ids)
            finished |= next_ids == eos_id
            out = np.concatenate([out, next_ids[:, None]], axis=1)
            if finished.all():
                break

        results = []
        for row in out[:, 1:]:
            ids = []
            for t in row:
                if t == eos_id or t == pad_id:
                    break
                ids.append(int(t))
            results.append(ids)
        return results[0] if single else results

    @staticmethod
    def _choose(probs: np.ndarray, temperature: float, top_k: int, rng: np.random.Generator) -> np.ndarray:
        """Pick one token id per row of probs (batch, vocab)."""
        if temperature <= 0:
            return np.argmax(probs, axis=-1)

        # Temperature: p ** (1 / T), renormalized. Done in log space for stability.
        logits = np.log(np.clip(probs, 1e-12, 1.0)) / temperature
        if top_k is not None and top_k < logits.shape[-1]:
            cutoff = np.sort(logits, axis=-1)[:, -top_k][:, None]
            logits = np.where(logits < cutoff, -np.inf, logits)
        logits = logits - logits.max(axis=-1, keepdims=True)
        p = np.exp(logits)
        p /= p.sum(axis=-1, keepdims=True)

        # Inverse-CDF sampling, one draw per row
        draws = rng.random((p.shape[0], 1))
        return np.minimum((np.cumsum(p, axis=-1) < draws).sum(axis=-1), p.shape[-1] - 1)

    # ------------------------------------------------------------ save and load

    def params(self) -> dict:
        """Live references to every trainable array, keyed by name."""
        modules = {"src_embedding": self.src_embedding, "tgt_embedding": self.tgt_embedding}
        for i, enc in enumerate(self.encoders):
            modules[f"encoder{i}"] = enc
        for i, dec in enumerate(self.decoders):
            modules[f"decoder{i}"] = dec
        modules["output"] = self.output
        return collect_params(**modules)

    def num_parameters(self) -> int:
        return sum(a.size for a in self.params().values())

    def save(self, path: str) -> None:
        """Save config and weights to a .npz file."""
        np.savez(path, __config__=json.dumps(asdict(self.config)), **self.params())

    @classmethod
    def load(cls, path: str) -> "Transformer":
        with np.load(path, allow_pickle=False) as data:
            model = cls(TransformerConfig(**json.loads(str(data["__config__"]))))
            for name, arr in model.params().items():
                arr[...] = data[name]
        return model

    # ------------------------------------------------------------------ helpers

    def _position(self, seq_len: int) -> np.ndarray:
        if seq_len > self.config.max_len:
            raise ValueError(f"Sequence length {seq_len} exceeds max_len {self.config.max_len}")
        return self.positions[:seq_len]
