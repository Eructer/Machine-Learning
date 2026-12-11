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

        self.m_w_q = rng.normal(size=(d_model, num_heads * d_k)) * 0.5
        self.m_w_o = rng.normal(size=(d_model, num_heads * d_k)) * 0.5

        # Mask
        self.m = np.zeros((d_model, num_heads * d_k), float)
        self.m[np.triu_indices(d_model, k = 1)] = -np.inf

        # Setup fnn
        self.fnn = Network()
        fnn.add_layer(Layer(d_model, d_model * 4, activation="lrelu"))
        fnn.add_layer(Layer(d_model * 4, d_model, activation="lrelu"))

        # Layer norm
        self.ln1 = LayerNorm(d_model)
        self.ln2 = LayerNorm(d_model)
        self.ln3 = LayerNorm(d_model)

        # Cache
        self._cache = []

    def forward(self, x: np.ndarray, enc_k: np.ndarray, enc_v: np.ndarray):
        mask_out, mask_weight = self._mask_multi_head_attention(x)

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
                "mask_att_out" : out,
                "weights" : attn,
                "concat" : concat,
                "l1_out" : l1_out,
                "att_out" : att_out,
                "att_weights" : att_weight,
                "att_concat" : att_concat,
                "l2_out" : l2_out,
                "ff_out" : ff_out,
                "ff_concat" : ff_concat,
                "l3_out" : l3_out,
                "input" : x
            }
        )

        return l3_out

    def backward(self, gradient, learning_rate):
        """"""
        
        # Get cached data
        c = self._cache.pop()
        ## Not mask components
        x, weights, concat = c["input"], c["att_weights"], c["att_concat"]
        ## Mask components
        mask_weights, mask_concat = c["mask_weights"], c["mask_concat"]
        ## Q, K, V
        q, k, v = self.w_q, self.w_k, self.w_v
        seq_len = x.shape[0]
        h, dk = self.num_heads, self.d_k

        # L3
        # ff
        # l2
        # multi-head attention
        # l1
        # masked multi-head attention

        # LN3 and residual
        d_ln3_out = self.ln3.backward(gradient, learning_rate)
        d_ff_in = self.fnn.backward(d_ln3_out, learning_rate)
        d_l2_out = d_ln3_out + d_ffn_in

        # LN2 and residual
        d_ln2_out = self.ln2.backward(gradiant, learning_rate)
        d_mha_out = d_l2_out
        d_x_res = d_ln2_out

        # Cross Multi-head attention
        d_concat = d_mha_out @ self.w_o.T
        dW_o = concat.T @ d_mha_out
        d_head_out = d_concat.reshape(seq_len, h, dk).transpose(1, 0, 2)

        dA = np.matmul(d_head_out, v.transpose(0, 2, 1))
        dV = np.matmul(weights.transpose(0, 2, 1), d_head_out)

        dS = weights * (dA - np.sum(dA * weights, axis = -1, keepdims = True))
        dS /= np.sqrt(dk)

        dQ = np.matmul(dS, k)
        dK = np.matmul(dS.transpose(1, 0, 2), q)

        merge = lambda t: t.transpose(1, 0, 2).reshape(seq_len, h * dk)

        dQf, dKf, dVf = merge(dQ), merge(dK), merge(dV)

        d_x = dQf @ self.w_q.T + dKf @ self.w_k.T + dVf @ self.w_v.T + d_x_res

        self.w_o -= learning_rate * dW_o
        self.w_q -= learning_rate * (x.T @ dQf)

        # Masked Multi-head attenion
        d_ln1_out = self.ln1.backward(gradient, learning_rate)
        d_m_mha_out = d_ln1_out
        d_m_x_res = d_ln1_out

        d_m_concat = d_m_mha_out @ self.m_w_o.T
        d_m_W_o = concat.T @ d_m_mha_out
        d_m_head_out = d_m_concat.reshape(seq_len, h, dk).transpose(1, 0, 2)

        d_m_A = np.matmul(d_m_head_out, v.transpose(0, 2, 1))
        d_m_V = np.matmul(weights.transpose(0, 2, 1), d_m_head_out)

        d_m_S = weights * (dA - np.sum(d_m_A * weights, axis = -1, keepdims = True))
        d_m_S /= np.sqrt(dk)

        d_m_Q = np.matmul(d_m_S, k)
        d_m_K = np.matmul(d_m_S.transpose(1, 0, 2), q)

        m_merge = lambda t: t.transpose(1, 0, 2).reshape(seq_len, h * dk)

        d_m_Qf, d_m_Kf, d_m_Vf = merge(d_m_Q), merge(d_m_K), merge(d_m_V)

        d_m_x = d_m_Qf @ self.m_w_q.T + dKf @ self.m_w_k.T + dVf @ self.m_w_v.T + d_m_x_res

        self.w_o -= learning_rate * dW_o
        self.w_q -= learning_rate * (x.T @ dQf)
        self.w_k -= learning_rate * (x.T @ dKf)
        self.w_v -= learning_rate * (x.T @ dVf)


        return d_x

    def _multi_head_attention(self, x: np.ndarray, enc_k: np.ndarray = None, enc_v: np.ndarray = None) -> tuple[np.ndarray, np.ndarray]:
        seq_leng, dim_model = x.shape
        d_k = self.d_k

        # Get Query, Keys, and Values values
        # Matrix multiplication of input with q, k, v weight matrices
        q = x @ self.w_q
        
        k = x @ enc_k
        v = x @ enc_v

        # Split
        q, k, v = self._split(q, seq_leng, self.num_heads, d_k), self._split(k, seq_leng, self.num_heads, d_k), self._split(v, seq_leng, self.num_heads, d_k)

        # Attention scores (Scaled dot product)
        # Matrix multiplication of query and key transposed
        # Divided by sqrt of d_k (keys dim)
        scores = (np.matmul(q, np.swapaxes(k, -1, -2)) / np.sqrt(d_k))

        # Softmax of raw scores
        weights = self._softmax(scores, axis=-1)

        head_out = np.matmul(weights, v)

        # Concat the outputs together
        concat = head_out.transpose(1, 0, 2).reshape(seq_leng, self.num_heads * d_k)
        output = concat @ self.w_o

        return output, weights

    def _masked_multi_head_attention(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        seq_leng, dim_model = x.shape
        d_k = w_q.shape[1] // num_heads

        # Get Query, Keys, and Values values
        # Matrix multiplication of input with q, k, v weight matrices
        q = x @ self.m_w_q
        
        k = x @ self.w_k
        v = x @ self.w_v

        # Split
        q, k, v = self._split(q, seq_leng, self.num_heads, d_k), self._split(k, seq_leng, self.num_heads, d_k), self._split(v, seq_leng, self.num_heads, d_k)

        # Attention scores (Scaled dot product)
        # Matrix multiplication of query and key transposed
        # Divided by sqrt of d_k (keys dim)
        scores = (np.matmul(q, np.swapaxes(k, -1, -2)) / np.sqrt(d_k))
        scores += self.m

        # Softmax of raw scores
        weights = self._softmax(scores, axis=-1)

        head_out = np.matmul(weights, v)

        # Concat the outputs together
        concat = head_out.transpose(1, 0, 2).reshape(seq_leng, self.num_heads * d_k)
        output = concat @ self.m_w_o

        return output, weights

    def _split(self, t: np.ndarray, seq_len: int, num_heads: int, d_k: int) -> np.ndarray:
        return t.reshape(seq_len, num_heads, d_k).transpose(1, 0, 2)

    def _softmax(self, x: np.ndarray, axis: int = -1) -> np.ndarray:
        m = np.max(x, axis=axis, keepdims=True)
        e = np.exp(x - m)
        return e / e.sum(axis=axis, keepdims=True)