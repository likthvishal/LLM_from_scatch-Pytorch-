import numpy as np


def softmax(x, axis=-1):
    x_shifted = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x_shifted)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def generate(model, start_tokens, max_new_tokens=100, temperature=1.0,
             top_k=None, top_p=None):
    tokens = list(start_tokens)

    for _ in range(max_new_tokens):
        context = np.array([tokens[-model.block_size:]])

        logits = model.forward(context)
        logits = logits[0, -1, :]

        if temperature != 1.0:
            logits = logits / temperature

        if top_k is not None:
            top_k_idx = np.argsort(logits)[-top_k:]
            mask = np.full_like(logits, -1e9)
            mask[top_k_idx] = logits[top_k_idx]
            logits = mask

        probs = softmax(logits)

        if top_p is not None:
            sorted_idx = np.argsort(probs)[::-1]
            sorted_probs = probs[sorted_idx]
            cumulative = np.cumsum(sorted_probs)
            cutoff_idx = np.searchsorted(cumulative, top_p) + 1
            mask = np.zeros_like(probs)
            mask[sorted_idx[:cutoff_idx]] = probs[sorted_idx[:cutoff_idx]]
            probs = mask / mask.sum()

        if temperature == 0:
            next_token = np.argmax(probs)
        else:
            next_token = np.random.choice(len(probs), p=probs)

        tokens.append(int(next_token))

    return tokens


def generate_greedy(model, start_tokens, max_new_tokens=100):
    return generate(model, start_tokens, max_new_tokens, temperature=0)


def generate_temperature(model, start_tokens, max_new_tokens=100, temperature=0.8):
    return generate(model, start_tokens, max_new_tokens, temperature=temperature)


def generate_top_k(model, start_tokens, max_new_tokens=100, k=10, temperature=0.8):
    return generate(model, start_tokens, max_new_tokens, temperature=temperature, top_k=k)


def generate_top_p(model, start_tokens, max_new_tokens=100, p=0.9, temperature=0.8):
    return generate(model, start_tokens, max_new_tokens, temperature=temperature, top_p=p)


if __name__ == "__main__":
    print("Generation functions defined.")
