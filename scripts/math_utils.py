import numpy as np


def softmax(x, axis=-1):
    x_shifted = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x_shifted)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def cross_entropy_loss(logits, targets):
    probs = softmax(logits, axis=-1)
    probs = np.clip(probs, 1e-12, 1.0)
    batch_size = logits.shape[0]
    correct_probs = probs[np.arange(batch_size), targets]
    loss = -np.mean(np.log(correct_probs))
    return loss


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))


def tanh(x):
    return np.tanh(x)


def gelu(x):
    return 0.5 * x * (1.0 + np.tanh(
        np.sqrt(2.0 / np.pi) * (x + 0.044715 * np.power(x, 3))
    ))


def layer_norm(x, gamma, beta, eps=1e-5):
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    x_norm = (x - mean) / np.sqrt(var + eps)
    return gamma * x_norm + beta


def matmul_manual(A, B):
    m, n = A.shape
    n2, p = B.shape
    assert n == n2, f"Inner dimensions must match: {n} != {n2}"

    result = np.zeros((m, p))
    for i in range(m):
        for j in range(p):
            for k in range(n):
                result[i, j] += A[i, k] * B[k, j]
    return result


def cosine_similarity(a, b):
    dot = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


if __name__ == "__main__":
    x = np.array([2.0, 1.0, 0.1])
    s = softmax(x)
    print(f"Softmax({x}) = {s}")
    print(f"Sum = {s.sum():.6f}")

    logits = np.array([[10.0, 0.0, 0.0]])
    targets = np.array([0])
    loss = cross_entropy_loss(logits, targets)
    print(f"\nCross-entropy: {loss:.6f}")

    logits_random = np.random.randn(1, 65)
    targets_random = np.array([0])
    loss_random = cross_entropy_loss(logits_random, targets_random)
    print(f"Cross-entropy (random): {loss_random:.4f}")

    A = np.random.randn(3, 4)
    B = np.random.randn(4, 2)
    manual = matmul_manual(A, B)
    numpy_result = np.dot(A, B)
    print(f"\nMatmul matches: {np.allclose(manual, numpy_result)}")

    x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    print(f"\nGELU({x}) = {gelu(x)}")
