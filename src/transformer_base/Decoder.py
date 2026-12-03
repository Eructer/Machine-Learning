import numpy as np
import json

from ..net_base import Layer
from ..net_base import Network
from .LNorm import LayerNorm

class Decoder:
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

        # Mask
        self.m = np.zeros((d_model, num_heads * d_k), float)
        self.m[np.triu_indices(d_model, k = 1)] = -np.inf

        # Setup fnn
        fnn = Network()
        net.add_layer(Layer(d_model, d_model * 4, activation="lrelu"))
        net.add_layer(Layer(d_model * 4, d_model, activation="lrelu"))

        # Layer norm
        self.ln1 = LayerNorm(d_model)
        self.ln2 = LayerNorm(d_model)
        self.ln3 = LayerNorm(d_model)

        # Cache
        self._cache = []

    def forward(self, x: np.ndarray, enc_k: np.ndarray, enc_v: np.ndarray):
        mask_out, mask_weight = self._multi_head_attention(x, mask=True)

        mask_concat = mask_out + x

        # Residual connection
        l1_out = self.ln1(mask_concat)

        att_out, att_weight = self._multi_head_attention(
            l1_out,
            enc_k=enc_k,
            enc_v=enc_v,
        )

        att_concat = att_out + l1_out

        l2_out = self.ln2(att_concat)

        ff_out = self.ffn.forward(l2_out)

        ff_concat = ff_out + l2_out

        l3_out = self.ln3(ff_concat)

        self._cache.append(
            {
                "mask_out" : mask_out,
                "mask_weights" : mask_weight,
                "mask_concat" : mask_concat,
                "att_out" : out,
                "weights" : attn,
                "concat" : concat,
                "l1_out" : l1_out,
                "att_out" : att_out,
                "att_weights" : att_weight,
                "att_concat" : att_concat,
                "l2_out" : l2_out,
                "ff_out" : ff_out,
                "ff_concat" : ff_concat,
                "l3_out" : l3_out
            }
        )

        return l3_out

    def backward(self, gradient, learning_rate):
        """"""
        # Get cached data
        c = self._cache.pop()
        x, weights, concat = c["input"], c["weights"], c["concat"]
        q, k, v = c["q"], c["k"], c["v"]
        seq_len = x.shape[0]
        h, dk = self.num_heads, self.d_k

        # LN2 and residual
        d_ln2_out = self.ln2.backward(gradient, learning_rate)
        d_ffn_in = self.ffn.backward(d_ln2_out, learning_rate)
        d_l1_out = d_ln2_out + d_ffn_in            # both uses of l1_out

        # LN1 and residual
        d_ln1_out = self.ln1.backward(d_l1_out, learning_rate)
        d_mha_out = d_ln1_out
        d_x_res = d_ln1_out

        # Output projection
        d_concat = d_mha_out @ self.w_o.T
        dW_o = concat.T @ d_mha_out
        d_head_out = d_concat.reshape(seq_len, h, dk).transpose(1, 0, 2)

        # O = A V
        dA = np.matmul(d_head_out, v.transpose(0, 2, 1))
        dV = np.matmul(weights.transpose(0, 2, 1), d_head_out)

        # Softmax, then the 1/sqrt(dk) scale
        dS = weights * (dA - np.sum(dA * weights, axis=-1, keepdims=True))
        dS /= np.sqrt(dk)

        # S = Q K^T
        dQ = np.matmul(dS, k)
        dK = np.matmul(dS.transpose(0, 2, 1), q)

        # Merge heads
        merge = lambda t: t.transpose(1, 0, 2).reshape(seq_len, h * dk)
        dQf, dKf, dVf = merge(dQ), merge(dK), merge(dV)

        # Input gradient (before weights change)
        d_x = dQf @ self.w_q.T + dKf @ self.w_k.T + dVf @ self.w_v.T + d_x_res

        # Updates
        self.w_o -= learning_rate * dW_o
        self.w_q -= learning_rate * (x.T @ dQf)
        self.w_k -= learning_rate * (x.T @ dKf)
        self.w_v -= learning_rate * (x.T @ dVf)

        return d_x


    def _multi_head_attention(
        self,
        x: np.ndarray,
        enc_k: np.ndarray = None,
        enc_v: np.ndarray = None,
        mask: bool = False,
        ) -> tuple[np.ndarray, np.ndarray]:
        seq_leng, dim_model = x.shape
        d_k = w_q.shape[1] // num_heads

        # Get Query, Keys, and Values values
        # Matrix multiplication of input with q, k, v weight matrices
        q = x @ self.w_q
        
        if enc_k and enc_v is None:
            k = x @ self.w_k
            v = x @ self.w_v
        elif enc_k and enc_v:
            k = x @ enc_k
            v = x @ enc_v

        # Split
        q, k, v = self._split(q, seq_leng, self.num_heads, d_k), self._split(k, seq_leng, self.num_heads, d_k), self._split(v, seq_leng, self.num_heads, d_k)

        # Attention scores (Scaled dot product)
        # Matrix multiplication of query and key transposed
        # Divided by sqrt of d_k (keys dim)
        scores = (np.matmul(q, np.swapaxes(k, -1, -2)) / np.sqrt(d_k))
        if mask:
            scores += self.m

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