import numpy as np
from collections import Counter


class CharTokenizer:
    def __init__(self):
        self.char_to_id = {}
        self.id_to_char = {}
        self.vocab_size = 0

    def train(self, text):
        chars = sorted(set(text))
        self.char_to_id = {ch: i for i, ch in enumerate(chars)}
        self.id_to_char = {i: ch for i, ch in enumerate(chars)}
        self.vocab_size = len(chars)

    def encode(self, text):
        return [self.char_to_id[ch] for ch in text]

    def decode(self, ids):
        return ''.join(self.id_to_char[i] for i in ids)


class BPETokenizer:
    def __init__(self):
        self.merges = {}
        self.vocab = {}
        self.token_to_id = {}

    def train(self, text, num_merges=100):
        tokens = list(text)
        vocab_set = sorted(set(tokens))
        self.vocab = {i: ch for i, ch in enumerate(vocab_set)}
        self.token_to_id = {ch: i for i, ch in enumerate(vocab_set)}
        next_id = len(vocab_set)

        for step in range(num_merges):
            pairs = Counter()
            for i in range(len(tokens) - 1):
                pairs[(tokens[i], tokens[i + 1])] += 1

            if not pairs:
                break

            best_pair = pairs.most_common(1)[0][0]
            best_count = pairs[best_pair]

            if best_count < 2:
                break

            merged = best_pair[0] + best_pair[1]
            self.merges[best_pair] = merged
            self.vocab[next_id] = merged
            self.token_to_id[merged] = next_id
            next_id += 1

            new_tokens = []
            i = 0
            while i < len(tokens):
                if i < len(tokens) - 1 and (tokens[i], tokens[i + 1]) == best_pair:
                    new_tokens.append(merged)
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1
            tokens = new_tokens

            if (step + 1) % 20 == 0:
                print(f"Merge {step + 1}/{num_merges}: '{best_pair[0]}' + '{best_pair[1]}' -> '{merged}'")

        self.vocab_size = len(self.vocab)

    def encode(self, text):
        tokens = list(text)

        for pair, merged in self.merges.items():
            new_tokens = []
            i = 0
            while i < len(tokens):
                if i < len(tokens) - 1 and (tokens[i], tokens[i + 1]) == pair:
                    new_tokens.append(merged)
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1
            tokens = new_tokens

        return [self.token_to_id[t] for t in tokens]

    def decode(self, ids):
        return ''.join(self.vocab[i] for i in ids)


if __name__ == "__main__":
    text = "hello world"
    ct = CharTokenizer()
    ct.train(text)
    encoded = ct.encode(text)
    decoded = ct.decode(encoded)
    print(f"CharTokenizer:")
    print(f"  Text: {text}")
    print(f"  Encoded: {encoded}")
    print(f"  Decoded: {decoded}")
    print(f"  Vocab size: {ct.vocab_size}")
    print(f"  Round-trip: {'PASS' if text == decoded else 'FAIL'}")

    print(f"\nBPETokenizer:")
    text = "the cat sat on the mat the cat sat"
    bpe = BPETokenizer()
    bpe.train(text, num_merges=20)
    encoded = bpe.encode(text)
    decoded = bpe.decode(encoded)
    print(f"  Text: {text}")
    print(f"  Encoded: {encoded}")
    print(f"  Decoded: {decoded}")
    print(f"  Vocab size: {bpe.vocab_size}")
    print(f"  Round-trip: {'PASS' if text == decoded else 'FAIL'}")
