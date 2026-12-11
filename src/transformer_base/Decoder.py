import numpy as np

from .Attention import MultiHeadAttention
from .FeedForward import FeedForward
from .LNorm import LayerNorm
from .Params import collect_params


class Decoder:
    """
    One decoder block: masked self-attention -> add & norm ->
    cross-attention over the encoder output -> add & norm ->
    feed-forward -> add & norm.

    Works on batches of shape (batch, seq, d_model). Call backward() once after
    each forward() (activations are cached from the most recent forward pass only).
    """

    def __init__(self, num_heads: int, d_model: int, rng: np.random.Generator = None):
        """

        num_heads (int): Number of heads in multi attention
        d_model (int): Input/output embedding dimension

        """
        self.num_heads = num_heads
        self.d_model = d_model

        self.self_attention = MultiHeadAttention(num_heads, d_model, rng)
        self.cross_attention = MultiHeadAttention(num_heads, d_model, rng)

        self.ffn = FeedForward(d_model)

        # Layer norm
        self.ln1 = LayerNorm(d_model)
        self.ln2 = LayerNorm(d_model)
        self.ln3 = LayerNorm(d_model)

    def forward(self, x: np.ndarray, enc_out: np.ndarray, src_mask: np.ndarray = None) -> np.ndarray:
        """
        x        : (batch, target_len, d_model) decoder input
        enc_out  : (batch, source_len, d_model) output of the last encoder block
                   (the two lengths may differ)
        src_mask : optional mask hiding padded source positions from cross-attention,
                   e.g. MultiHeadAttention.padding_mask(src_ids, pad_id)
        """
        # Masked self-attention: the mask depends on this call's sequence length.
        # It also keeps real positions from seeing the padding that follows them.
        mask = MultiHeadAttention.causal_mask(x.shape[1])
        sa_out = self.self_attention.forward(x, mask=mask)
        l1_out = self.ln1.forward(x + sa_out)

        # Cross-attention: queries from the decoder, keys/values from the encoder
        ca_out = self.cross_attention.forward(l1_out, enc_out, mask=src_mask)
        l2_out = self.ln2.forward(l1_out + ca_out)

        ff_out = self.ffn.forward(l2_out)

        return self.ln3.forward(l2_out + ff_out)

    def backward(self, gradient: np.ndarray, learning_rate: float):
        """
        Returns (d_x, d_enc_out): gradients w.r.t. the decoder input and the
        encoder output. With several decoder blocks, add up their d_enc_out
        before calling the encoder's backward.
        """
        # LN3 and residual: l2_out feeds both the FFN and the residual
        d_sum3 = self.ln3.backward(gradient, learning_rate)
        d_l2_out = d_sum3 + self.ffn.backward(d_sum3, learning_rate)

        # LN2 and residual: l1_out feeds both cross-attention (queries) and the residual
        d_sum2 = self.ln2.backward(d_l2_out, learning_rate)
        d_ca_q, d_enc_out = self.cross_attention.backward(d_sum2, learning_rate)
        d_l1_out = d_sum2 + d_ca_q

        # LN1 and residual: x feeds both masked self-attention and the residual
        d_sum1 = self.ln1.backward(d_l1_out, learning_rate)
        d_sa_q, d_sa_kv = self.self_attention.backward(d_sum1, learning_rate)
        d_x = d_sum1 + d_sa_q + d_sa_kv

        return d_x, d_enc_out

    def params(self) -> dict:
        """Live references to every trainable array, keyed by name."""
        return collect_params(
            self_attention=self.self_attention, cross_attention=self.cross_attention,
            ln1=self.ln1, ln2=self.ln2, ln3=self.ln3, ffn=self.ffn,
        )
