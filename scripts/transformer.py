import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))
from attention import MultiHeadAttention, create_causal_mask


def softmax(x, axis=-1):
    x_shifted = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x_shifted)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def gelu(x):
    return 0.5 * x * (1.0 + np.tanh(
        np.sqrt(2.0 / np.pi) * (x + 0.044715 * np.power(x, 3))
    ))


class LayerNorm:
    def __init__(self, dim, eps=1e-5):
        self.gamma = np.ones(dim)
        self.beta = np.zeros(dim)
        self.eps = eps

    def forward(self, x):
        self.mean = np.mean(x, axis=-1, keepdims=True)
        self.var = np.var(x, axis=-1, keepdims=True)
        self.x_norm = (x - self.mean) / np.sqrt(self.var + self.eps)
        return self.gamma * self.x_norm + self.beta


class FeedForward:
    def __init__(self, embed_dim):
        hidden_dim = 4 * embed_dim
        scale1 = np.sqrt(1.0 / embed_dim)
        scale2 = np.sqrt(1.0 / hidden_dim)
        self.W1 = np.random.randn(embed_dim, hidden_dim) * scale1
        self.b1 = np.zeros(hidden_dim)
        self.W2 = np.random.randn(hidden_dim, embed_dim) * scale2
        self.b2 = np.zeros(embed_dim)

    def forward(self, x):
        self.hidden = x @ self.W1 + self.b1
        self.activated = gelu(self.hidden)
        return self.activated @ self.W2 + self.b2


class TransformerBlock:
    def __init__(self, embed_dim, n_heads):
        self.ln1 = LayerNorm(embed_dim)
        self.attn = MultiHeadAttention(embed_dim, n_heads)
        self.ln2 = LayerNorm(embed_dim)
        self.ffn = FeedForward(embed_dim)

    def forward(self, x, mask=None):
        normed = self.ln1.forward(x)
        attn_out, weights = self.attn.forward(normed, mask)
        x = x + attn_out

        normed = self.ln2.forward(x)
        ffn_out = self.ffn.forward(normed)
        x = x + ffn_out

        return x, weights


if __name__ == "__main__":
    batch_size = 2
    seq_len = 8
    embed_dim = 128
    n_heads = 4

    x = np.random.randn(batch_size, seq_len, embed_dim)
    mask = create_causal_mask(seq_len)

    block = TransformerBlock(embed_dim, n_heads)
    output, weights = block.forward(x, mask)

    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Weights shape: {weights.shape}")
