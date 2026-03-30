import numpy as np


def softmax(x, axis=-1):
    x_shifted = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x_shifted)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


class SingleHeadAttention:
    def __init__(self, embed_dim, head_dim):
        scale = np.sqrt(1.0 / embed_dim)
        self.W_q = np.random.randn(embed_dim, head_dim) * scale
        self.W_k = np.random.randn(embed_dim, head_dim) * scale
        self.W_v = np.random.randn(embed_dim, head_dim) * scale
        self.head_dim = head_dim

    def forward(self, x, mask=None):
        Q = x @ self.W_q
        K = x @ self.W_k
        V = x @ self.W_v

        d_k = self.head_dim
        scores = Q @ K.transpose(0, 2, 1) / np.sqrt(d_k)

        if mask is not None:
            scores = np.where(mask, scores, -1e9)

        weights = softmax(scores, axis=-1)

        output = weights @ V

        return output, weights


class MultiHeadAttention:
    def __init__(self, embed_dim, n_heads):
        assert embed_dim % n_heads == 0, "embed_dim must be divisible by n_heads"
        self.n_heads = n_heads
        self.head_dim = embed_dim // n_heads
        self.embed_dim = embed_dim

        scale = np.sqrt(1.0 / embed_dim)
        self.W_q = np.random.randn(embed_dim, embed_dim) * scale
        self.W_k = np.random.randn(embed_dim, embed_dim) * scale
        self.W_v = np.random.randn(embed_dim, embed_dim) * scale
        self.W_o = np.random.randn(embed_dim, embed_dim) * scale

    def forward(self, x, mask=None):
        batch_size, seq_len, _ = x.shape

        Q = x @ self.W_q
        K = x @ self.W_k
        V = x @ self.W_v

        Q = Q.reshape(batch_size, seq_len, self.n_heads, self.head_dim)
        K = K.reshape(batch_size, seq_len, self.n_heads, self.head_dim)
        V = V.reshape(batch_size, seq_len, self.n_heads, self.head_dim)

        Q = Q.transpose(0, 2, 1, 3)
        K = K.transpose(0, 2, 1, 3)
        V = V.transpose(0, 2, 1, 3)

        d_k = self.head_dim
        scores = Q @ K.transpose(0, 1, 3, 2) / np.sqrt(d_k)

        if mask is not None:
            scores = np.where(mask, scores, -1e9)

        weights = softmax(scores, axis=-1)

        output = weights @ V

        output = output.transpose(0, 2, 1, 3)
        output = output.reshape(batch_size, seq_len, self.embed_dim)

        output = output @ self.W_o

        return output, weights


def create_causal_mask(seq_len):
    return np.tril(np.ones((seq_len, seq_len), dtype=bool))


if __name__ == "__main__":
    batch_size = 2
    seq_len = 8
    embed_dim = 128
    n_heads = 4

    x = np.random.randn(batch_size, seq_len, embed_dim)
    mask = create_causal_mask(seq_len)

    sha = SingleHeadAttention(embed_dim, head_dim=32)
    out, weights = sha.forward(x, mask)
    print(f"Single-head output: {out.shape}")
    print(f"Attention weights: {weights.shape}")
    print(f"Weights sum to 1: {np.allclose(weights.sum(axis=-1), 1.0)}")

    mha = MultiHeadAttention(embed_dim, n_heads)
    out, weights = mha.forward(x, mask)
    print(f"\nMulti-head output: {out.shape}")
    print(f"Weights per head: {weights.shape}")
