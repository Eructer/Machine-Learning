import numpy as np
import json

from ..net_base import Layer
from .LNorm import LayerNorm

class Encoder:
    def __init__(self, layers):
        self.layers = layers



    def _multi_head_attention(
        self,
        w_q: np.ndarray,
        w_k: np.ndarray,
        w_v: np.ndarray,
        w_o: np.ndarray,
        num_heads: int,
        ) -> tuple[np.ndarray, np.ndarray]:
        seq_leng, dim_model = x.shape
        d_k = w_q.shape[1] // num_heads

        # Get Query, Keys, and Values values
        # Matrix multiplication of input with q, k, v weight matrices
        q = x @ w_q
        k = x @ w_k
        v = x @ w_v

        # Split
        q, k, v = self._split(q, seq_leng, num_heads, d_k), self._split(k, seq_leng, num_heads, d_k), self._split(v, seq_leng, num_heads, d_k)

        # Attention scores (Scaled dot product)
        # Matrix multiplication of query and key transposed
        # Divided by sqrt of d_k (keys dim)
        scores = np.matmul(q, np.swapaxes(k, -1, -2)) / np.sqrt(d_k)
        # Softmax of raw scores
        weights = self._softmax(scores, axis=-1)

        head_out = np.matmul(weights, v)

        # Concat the outputs together
        concat = head_out.transpose(1, 0, 2).reshape(seq_leng, num_heads * d_k)
        output = concat @ w_o

        return output, weights

    def _split(self, t: np.ndarray, seq_leng: int, num_heads: int, d_k: int) -> np.ndarray:
        return t.reshape(sequence_len, num_heads, d_k).transpose(1, 0, 2)

    def _ffn(self):
        pass

    def _residual(self):
        pass

    def _softmax(self, x: np.ndarray, axis: int = -1) -> np.ndarray:
        m = np.max(x, axis=axis, keepdims=True)
        e = np.exp(x - m)
        return e / e.sum(axis=axis, keepdims=True)
    