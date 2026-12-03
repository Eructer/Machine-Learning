import numpy as np
import json

from ..net_base import Layer
from ..net_base import Network
from .LNorm import LayerNorm

class Encoder:
    def __init__(self, num_heads: int, d_model: int):
        """

        num_heads (int): Number of heads in multi attention
        d_model (int): Input/output embedding dimension

        """
        self.num_heads = num_heads
        self.d_k = d_model // self.num_heads

        # Initialize weight matrices
        rng = np.random.default_rng(0)
        self.w_q = rng.normal(size=(d_model, num_heads * d_k)) * 0.5
        self.w_k = rng.normal(size=(d_model, num_heads * d_k)) * 0.5
        self.w_v = rng.normal(size=(d_model, num_heads * d_k)) * 0.5
        self.w_o = rng.normal(size=(d_model, num_heads * d_k)) * 0.5

        # Setup fnn
        fnn = Network()
        net.add_layer(Layer(d_model, d_model * 4, activation="lrelu"))
        net.add_layer(Layer(d_model * 4, d_model, activation="lrelu"))

        # Layer norm
        self.ln1 = LayerNorm(d_model)
        self.ln2 = LayerNorm(d_model)

        # Cache
        self._cache = []

    def forward(self, x: np.ndarray):
        out, attn = self._multi_head_attention(x)

        self.cache_input = x
        self.cache_mha_weights = attn

        # Residual connection
        l1_out = self.ln1(out + x)

        ff_out = self.ffn.forward(out)

        l2_out = self.ln2(ff_out + l1_out)

        self._cache.append(
            {
                "att_out" : out,
                "l1_out" : l1_out,
                "ff_out" : ff_out,
                "l2_out" : l2_out,
                "input" : x
            }
        )

        return l2_out

    def backward(self, gradient, learning_rate):
        d_residual = self.ln2.backward(gradient.astype(numpy.float32), learning_rate)

        d_att = d_residual.astype(numpy.float32)

        d_ffn = d_residual.astype(numpy.float32)

        d_ffn = self.ffn.layers[1].backward(d_ffn, None, learning_rate)

        d_ffn = self.ffn.layers[0].backward(d_ffn, None, learning_rate)

        d_att = self.ln1.backward(d_att, learning_rate)

        gradient = 


    def _multi_head_attention(
        self,
        x: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray]:
        seq_leng, dim_model = x.shape
        d_k = w_q.shape[1] // num_heads

        # Get Query, Keys, and Values values
        # Matrix multiplication of input with q, k, v weight matrices
        q = x @ self.w_q
        k = x @ self.w_k
        v = x @ self.w_v

        # Split
        q, k, v = self._split(q, seq_leng, self.num_heads, d_k), self._split(k, seq_leng, self.num_heads, d_k), self._split(v, seq_leng, self.num_heads, d_k)

        # Attention scores (Scaled dot product)
        # Matrix multiplication of query and key transposed
        # Divided by sqrt of d_k (keys dim)
        scores = np.matmul(q, np.swapaxes(k, -1, -2)) / np.sqrt(d_k)
        # Softmax of raw scores
        weights = self._softmax(scores, axis=-1)

        head_out = np.matmul(weights, v)

        # Concat the outputs together
        concat = head_out.transpose(1, 0, 2).reshape(seq_leng, self.num_heads * d_k)
        output = concat @ self.w_o

        return output, weights

    

    def _split(self, t: np.ndarray, seq_leng: int, num_heads: int, d_k: int) -> np.ndarray:
        return t.reshape(sequence_len, num_heads, d_k).transpose(1, 0, 2)

    def _softmax(self, x: np.ndarray, axis: int = -1) -> np.ndarray:
        m = np.max(x, axis=axis, keepdims=True)
        e = np.exp(x - m)
        return e / e.sum(axis=axis, keepdims=True)
    
