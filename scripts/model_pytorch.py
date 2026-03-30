import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os


class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, n_heads, block_size):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = embed_dim // n_heads

        self.qkv_proj = nn.Linear(embed_dim, 3 * embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)

        self.register_buffer('mask',
            torch.tril(torch.ones(block_size, block_size)).bool())

    def forward(self, x):
        B, T, C = x.shape
        qkv = self.qkv_proj(x)
        Q, K, V = qkv.chunk(3, dim=-1)

        Q = Q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        scores = Q @ K.transpose(-2, -1) / (self.head_dim ** 0.5)
        scores = scores.masked_fill(~self.mask[:T, :T], float('-inf'))
        weights = F.softmax(scores, dim=-1)

        out = (weights @ V).transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)


class FeedForward(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.GELU(),
            nn.Linear(4 * embed_dim, embed_dim),
        )

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, n_heads, block_size, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadAttention(embed_dim, n_heads, block_size)
        self.ln2 = nn.LayerNorm(embed_dim)
        self.ffn = FeedForward(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.dropout(self.attn(self.ln1(x)))
        x = x + self.dropout(self.ffn(self.ln2(x)))
        return x


class GPT(nn.Module):
    def __init__(self, vocab_size=65, embed_dim=128, n_heads=4,
                 n_layers=4, block_size=64, dropout=0.1):
        super().__init__()
        self.block_size = block_size

        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.position_embedding = nn.Embedding(block_size, embed_dim)
        self.dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, n_heads, block_size, dropout)
            for _ in range(n_layers)
        ])

        self.ln_final = nn.LayerNorm(embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)

        self.token_embedding.weight = self.lm_head.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, token_ids, targets=None):
        B, T = token_ids.shape
        device = token_ids.device

        tok_emb = self.token_embedding(token_ids)
        pos_emb = self.position_embedding(torch.arange(T, device=device))
        x = self.dropout(tok_emb + pos_emb)

        for block in self.blocks:
            x = block(x)

        x = self.ln_final(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        return logits, loss

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def generate(self, start_tokens, max_new_tokens=100, temperature=0.8,
                 top_k=None, top_p=None):
        self.eval()
        tokens = list(start_tokens)

        for _ in range(max_new_tokens):
            context = torch.tensor([tokens[-self.block_size:]], dtype=torch.long)
            if next(self.parameters()).is_cuda:
                context = context.cuda()

            logits, _ = self(context)
            logits = logits[0, -1, :] / temperature

            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[-1]] = float('-inf')

            probs = F.softmax(logits, dim=-1)

            if top_p is not None:
                sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                cumulative = torch.cumsum(sorted_probs, dim=-1)
                mask = cumulative - sorted_probs > top_p
                sorted_probs[mask] = 0.0
                sorted_probs /= sorted_probs.sum()
                original_idx = sorted_idx[torch.multinomial(sorted_probs, 1)]
                next_token = original_idx.item()
            else:
                next_token = torch.multinomial(probs, 1).item()

            tokens.append(next_token)

        self.train()
        return tokens


def train_model(model, train_data, val_data, chars, n_steps=5000,
                batch_size=32, block_size=64, lr=3e-4, eval_interval=500):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    id_to_char = {i: ch for i, ch in enumerate(chars)}
    decode = lambda ids: ''.join(id_to_char[i] for i in ids)

    def get_batch(data, batch_size, block_size):
        starts = np.random.randint(0, len(data) - block_size - 1, size=batch_size)
        x = torch.stack([torch.from_numpy(data[s:s+block_size].copy()) for s in starts])
        y = torch.stack([torch.from_numpy(data[s+1:s+block_size+1].copy()) for s in starts])
        return x.to(device), y.to(device)

    train_losses = []
    val_losses = []

    for step in range(n_steps):
        x, y = get_batch(train_data, batch_size, block_size)
        logits, loss = model(x, y)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        train_losses.append(loss.item())

        if step % eval_interval == 0 or step == n_steps - 1:
            model.eval()
            with torch.no_grad():
                vx, vy = get_batch(val_data, batch_size, block_size)
                _, vloss = model(vx, vy)
                val_losses.append(vloss.item())

            prompt_ids = [0]
            generated = model.generate(prompt_ids, max_new_tokens=100,
                                       temperature=0.8, top_k=10)
            sample = decode(generated)

            print(f"Step {step:5d}: train={loss.item():.4f}, val={vloss.item():.4f}")
            print(f"  Sample: {sample[:80]}...")
            print()
            model.train()

    return train_losses, val_losses


if __name__ == "__main__":
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'tiny_shakespeare.txt')
    with open(data_path, 'r', encoding='utf-8') as f:
        text = f.read()

    chars = sorted(set(text))
    char_to_id = {ch: i for i, ch in enumerate(chars)}
    data = np.array([char_to_id[ch] for ch in text], dtype=np.int64)
    split = int(0.9 * len(data))

    model = GPT(vocab_size=len(chars), embed_dim=128, n_heads=4,
                n_layers=4, block_size=64)
    print(f"Parameters: {model.count_parameters():,}")

    train_losses, val_losses = train_model(
        model, data[:split], data[split:], chars,
        n_steps=3000, batch_size=32, block_size=64, lr=3e-4
    )
