import numpy as np


class TokenEmbedding:
    def __init__(self, vocab_size, embed_dim):
        scale = np.sqrt(1.0 / embed_dim)
        self.weight = np.random.randn(vocab_size, embed_dim) * scale
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim

    def forward(self, token_ids):
        return self.weight[token_ids]

    def backward(self, token_ids, grad_output):
        grad_weight = np.zeros_like(self.weight)
        np.add.at(grad_weight, token_ids, grad_output)
        return grad_weight


def get_positional_encoding(max_seq_len, embed_dim):
    pe = np.zeros((max_seq_len, embed_dim))
    position = np.arange(max_seq_len)[:, np.newaxis]

    div_term = np.exp(
        np.arange(0, embed_dim, 2) * -(np.log(10000.0) / embed_dim)
    )

    pe[:, 0::2] = np.sin(position * div_term)
    pe[:, 1::2] = np.cos(position * div_term)

    return pe


if __name__ == "__main__":
    vocab_size = 65
    embed_dim = 128

    emb = TokenEmbedding(vocab_size, embed_dim)
    token_ids = np.array([[0, 1, 2, 3], [4, 5, 6, 7]])
    output = emb.forward(token_ids)
    print(f"Token embedding: input {token_ids.shape} -> output {output.shape}")

    pe = get_positional_encoding(64, embed_dim)
    print(f"Positional encoding shape: {pe.shape}")

    combined = output + pe[:4]
    print(f"Combined shape: {combined.shape}")
