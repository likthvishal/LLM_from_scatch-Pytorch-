import numpy as np
import os
import sys
sys.path.insert(0, os.path.dirname(__file__))
from model import GPT, softmax, cross_entropy_loss


def get_batch(data, batch_size, block_size):
    starts = np.random.randint(0, len(data) - block_size - 1, size=batch_size)
    x = np.stack([data[s:s + block_size] for s in starts])
    y = np.stack([data[s + 1:s + block_size + 1] for s in starts])
    return x, y


def compute_loss(model, x, y):
    logits = model.forward(x)
    B, T, V = logits.shape
    loss = cross_entropy_loss(logits.reshape(-1, V), y.reshape(-1))
    return loss


def compute_gradients_numerical(model, x, y, eps=1e-4):
    params = model.get_all_parameters()
    grads = []

    for param in params:
        grad = np.zeros_like(param)
        flat = param.ravel()
        n_sample = min(len(flat), 50)
        indices = np.random.choice(len(flat), n_sample, replace=False)

        for idx in indices:
            old_val = flat[idx]

            flat[idx] = old_val + eps
            loss_plus = compute_loss(model, x, y)

            flat[idx] = old_val - eps
            loss_minus = compute_loss(model, x, y)

            flat[idx] = old_val
            grad.ravel()[idx] = (loss_plus - loss_minus) / (2 * eps)

        grads.append(grad)

    return grads


def sgd_step(model, grads, lr=0.01):
    params = model.get_all_parameters()
    for param, grad in zip(params, grads):
        param -= lr * grad


def train(model, train_data, val_data, n_steps=100, batch_size=4,
          block_size=32, lr=0.01, eval_interval=10):
    train_losses = []
    val_losses = []

    for step in range(n_steps):
        x, y = get_batch(train_data, batch_size, block_size)

        loss = compute_loss(model, x, y)
        train_losses.append(loss)

        grads = compute_gradients_numerical(model, x, y)

        sgd_step(model, grads, lr)

        if step % eval_interval == 0 or step == n_steps - 1:
            vx, vy = get_batch(val_data, batch_size, block_size)
            val_loss = compute_loss(model, vx, vy)
            val_losses.append(val_loss)
            print(f"Step {step:4d}: train_loss={loss:.4f}, val_loss={val_loss:.4f}")

    return train_losses, val_losses


if __name__ == "__main__":
    with open(os.path.join(os.path.dirname(__file__), '..', 'data', 'tiny_shakespeare.txt'), 'r') as f:
        text = f.read()

    chars = sorted(set(text))
    char_to_id = {ch: i for i, ch in enumerate(chars)}
    data = np.array([char_to_id[ch] for ch in text], dtype=np.int64)

    split = int(0.9 * len(data))
    train_data = data[:split]
    val_data = data[split:]

    model = GPT(vocab_size=len(chars), embed_dim=64, n_heads=4,
                n_layers=2, block_size=32)

    print(f"Parameters: {model.count_parameters():,}")
    print(f"Training on {len(train_data):,} tokens...")

    train_losses, val_losses = train(
        model, train_data, val_data,
        n_steps=20, batch_size=4, block_size=32, lr=0.01
    )
