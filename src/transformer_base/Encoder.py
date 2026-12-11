import numpy as np

from .Attention import MultiHeadAttention
from .FeedForward import FeedForward
from .LNorm import LayerNorm
from .Params import collect_params


class Encoder:
    """
    One encoder block: self-attention -> add & norm -> feed-forward -> add & norm.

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

        self.attention = MultiHeadAttention(num_heads, d_model, rng)

        self.ffn = FeedForward(d_model)

        # Layer norm
        self.ln1 = LayerNorm(d_model)
        self.ln2 = LayerNorm(d_model)

    def forward(self, x: np.ndarray, mask: np.ndarray = None) -> np.ndarray:
        """
        x    : (batch, seq, d_model)
        mask : optional attention mask, e.g. MultiHeadAttention.padding_mask(src_ids, pad_id)
        """
        att_out = self.attention.forward(x, mask=mask)

        # Residual connection + norm
        l1_out = self.ln1.forward(x + att_out)

        ff_out = self.ffn.forward(l1_out)

        return self.ln2.forward(l1_out + ff_out)

    def backward(self, gradient: np.ndarray, learning_rate: float) -> np.ndarray:
        """Returns the gradient w.r.t. the block input."""
        # LN2 and residual: l1_out feeds both the FFN and the residual
        d_sum2 = self.ln2.backward(gradient, learning_rate)
        d_l1_out = d_sum2 + self.ffn.backward(d_sum2, learning_rate)

        # LN1 and residual: x feeds both attention and the residual
        d_sum1 = self.ln1.backward(d_l1_out, learning_rate)
        d_x_q, d_x_kv = self.attention.backward(d_sum1, learning_rate)

        return d_sum1 + d_x_q + d_x_kv

    def params(self) -> dict:
        """Live references to every trainable array, keyed by name."""
        return collect_params(
            attention=self.attention, ln1=self.ln1, ln2=self.ln2, ffn=self.ffn,
        )
