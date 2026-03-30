import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))


def softmax(x, axis=-1):
    x_shifted = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x_shifted)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)

def gelu(x):
    return 0.5 * x * (1.0 + np.tanh(
        np.sqrt(2.0 / np.pi) * (x + 0.044715 * np.power(x, 3))
    ))

def cross_entropy_loss(logits, targets):
    probs = softmax(logits, axis=-1)
    probs = np.clip(probs, 1e-12, 1.0)
    batch_size = logits.shape[0]
    correct_probs = probs[np.arange(batch_size), targets]
    return -np.mean(np.log(correct_probs))


class LayerNorm:
    def __init__(self, dim, eps=1e-5):
        self.gamma = np.ones(dim)
        self.beta = np.zeros(dim)
        self.eps = eps

    def forward(self, x):
        mean = np.mean(x, axis=-1, keepdims=True)
        var = np.var(x, axis=-1, keepdims=True)
        x_norm = (x - mean) / np.sqrt(var + self.eps)
        return self.gamma * x_norm + self.beta


class MultiHeadAttention:
    def __init__(self, embed_dim, n_heads):
        self.n_heads = n_heads
        self.head_dim = embed_dim // n_heads
        self.embed_dim = embed_dim
        scale = np.sqrt(1.0 / embed_dim)
        self.W_q = np.random.randn(embed_dim, embed_dim) * scale
        self.W_k = np.random.randn(embed_dim, embed_dim) * scale
        self.W_v = np.random.randn(embed_dim, embed_dim) * scale
        self.W_o = np.random.randn(embed_dim, embed_dim) * scale

    def forward(self, x, mask=None):
        B, T, C = x.shape
        Q = (x @ self.W_q).reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        K = (x @ self.W_k).reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        V = (x @ self.W_v).reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        scores = Q @ K.transpose(0, 1, 3, 2) / np.sqrt(self.head_dim)
        if mask is not None:
            scores = np.where(mask, scores, -1e9)
        weights = softmax(scores, axis=-1)
        out = (weights @ V).transpose(0, 2, 1, 3).reshape(B, T, C)
        return out @ self.W_o, weights


class FeedForward:
    def __init__(self, embed_dim):
        hidden_dim = 4 * embed_dim
        self.W1 = np.random.randn(embed_dim, hidden_dim) * np.sqrt(1.0 / embed_dim)
        self.b1 = np.zeros(hidden_dim)
        self.W2 = np.random.randn(hidden_dim, embed_dim) * np.sqrt(1.0 / hidden_dim)
        self.b2 = np.zeros(embed_dim)

    def forward(self, x):
        hidden = gelu(x @ self.W1 + self.b1)
        return hidden @ self.W2 + self.b2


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


class GPT:
    def __init__(self, vocab_size=65, embed_dim=128, n_heads=4, n_layers=4, block_size=64):
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.block_size = block_size

        np.random.seed(42)

        scale = np.sqrt(1.0 / embed_dim)
        self.token_embedding = np.random.randn(vocab_size, embed_dim) * scale

        self.pos_encoding = self._make_positional_encoding(block_size, embed_dim)

        self.blocks = [TransformerBlock(embed_dim, n_heads) for _ in range(n_layers)]

        self.ln_final = LayerNorm(embed_dim)

        self.lm_head = np.random.randn(embed_dim, vocab_size) * scale

    def _make_positional_encoding(self, max_len, dim):
        pe = np.zeros((max_len, dim))
        position = np.arange(max_len)[:, np.newaxis]
        div_term = np.exp(np.arange(0, dim, 2) * -(np.log(10000.0) / dim))
        pe[:, 0::2] = np.sin(position * div_term)
        pe[:, 1::2] = np.cos(position * div_term)
        return pe

    def forward(self, token_ids):
        B, T = token_ids.shape

        x = self.token_embedding[token_ids]

        x = x + self.pos_encoding[:T]

        mask = np.tril(np.ones((T, T), dtype=bool))

        for block in self.blocks:
            x, _ = block.forward(x, mask)

        x = self.ln_final.forward(x)

        logits = x @ self.lm_head

        return logits

    def count_parameters(self):
        total = 0

        total += self.token_embedding.size

        for block in self.blocks:
            total += block.ln1.gamma.size + block.ln1.beta.size
            total += block.ln2.gamma.size + block.ln2.beta.size
            total += block.attn.W_q.size + block.attn.W_k.size
            total += block.attn.W_v.size + block.attn.W_o.size
            total += block.ffn.W1.size + block.ffn.b1.size
            total += block.ffn.W2.size + block.ffn.b2.size

        total += self.ln_final.gamma.size + self.ln_final.beta.size

        total += self.lm_head.size

        return total

    def get_all_parameters(self):
        params = [self.token_embedding]
        for block in self.blocks:
            params.extend([
                block.ln1.gamma, block.ln1.beta,
                block.attn.W_q, block.attn.W_k, block.attn.W_v, block.attn.W_o,
                block.ln2.gamma, block.ln2.beta,
                block.ffn.W1, block.ffn.b1, block.ffn.W2, block.ffn.b2,
            ])
        params.extend([self.ln_final.gamma, self.ln_final.beta])
        params.append(self.lm_head)
        return params


if __name__ == "__main__":
    model = GPT(vocab_size=65, embed_dim=128, n_heads=4, n_layers=4, block_size=64)

    token_ids = np.random.randint(0, 65, size=(2, 16))
    logits = model.forward(token_ids)

    print(f"Input shape: {token_ids.shape}")
    print(f"Output shape: {logits.shape}")
    print(f"Total parameters: {model.count_parameters():,}")

    targets = np.random.randint(0, 65, size=(2, 16))
    flat_logits = logits.reshape(-1, 65)
    flat_targets = targets.reshape(-1)
    loss = cross_entropy_loss(flat_logits, flat_targets)
    print(f"\nRandom model loss: {loss:.4f}")
    print(f"Expected: {np.log(65):.4f}")
    print(f"Match: {'YES' if abs(loss - np.log(65)) < 1.5 else 'NO'}")
