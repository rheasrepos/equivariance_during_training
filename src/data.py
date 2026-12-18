"""All (a, b) -> a*b pairs for a group, split into train/test with a fixed fraction."""
import numpy as np
import torch


def make_dataset(group, train_frac: float, seed: int):
    n = group.n
    a, b = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    a, b = a.ravel(), b.ravel()
    c = group.table[a, b]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(a))
    n_train = int(train_frac * len(a))
    tr, te = perm[:n_train], perm[n_train:]

    def pack(idx):
        # tokens: [a, b, '='] with '=' = n (extra token), target = c
        x = np.stack([a[idx], b[idx], np.full(len(idx), n)], axis=1)
        return torch.tensor(x, dtype=torch.long), torch.tensor(c[idx], dtype=torch.long)

    (xtr, ytr), (xte, yte) = pack(tr), pack(te)
    return dict(x_train=xtr, y_train=ytr, x_test=xte, y_test=yte,
                idx_train=torch.tensor(tr), idx_test=torch.tensor(te))


def make_op_dataset(n, op_token, train_frac, seed):
    """Nov 20 (Rhea): inputs with an operation token, 'a op b =' (4 tokens). Tokens: numbers 0..n-1, '=' = n,
    '+' = n + 1, '-' = n + 2. op_token 'plus': only a + b mod n (the '+' token is constant, like '=').
    'mixed': a + b and a - b mod n. For each operation, train_frac of ITS pairs are training pairs (separate draws).
    Returns the usual keys plus op_train / op_test (0 = +, 1 = -) and pair_train / pair_test (a * n + b)."""
    ops = [0] if op_token == "plus" else [0, 1]
    rng = np.random.default_rng(seed)
    a, b = np.divmod(np.arange(n * n), n); parts = {"train": [], "test": []}
    for op in ops:
        perm = rng.permutation(n * n); k = int(train_frac * n * n)
        for name, idx in (("train", perm[:k]), ("test", perm[k:])):
            parts[name].append((idx, np.full(len(idx), op)))
    out = {}
    for name, lst in parts.items():
        pair = np.concatenate([p for p, _ in lst]); op = np.concatenate([o for _, o in lst])
        aa, bb = a[pair], b[pair]
        x = np.stack([aa, n + 1 + op, bb, np.full(len(pair), n)], 1)
        y = np.where(op == 0, (aa + bb) % n, (aa - bb) % n)
        out[f"x_{name}"] = torch.tensor(x, dtype=torch.long); out[f"y_{name}"] = torch.tensor(y, dtype=torch.long)
        out[f"op_{name}"] = torch.tensor(op); out[f"pair_{name}"] = torch.tensor(pair)
        out[f"idx_{name}"] = torch.arange(len(pair)) + (0 if name == "train" else 10 ** 9)   # not pair indices: see pair_*
    return out
