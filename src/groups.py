"""Finite groups used in the project. Each group exposes:
    n          : order of the group
    mul(a, b)  : index of a*b  (vectorized over numpy int arrays)
    table      : (n, n) int array, table[a, b] = a*b
    name
"""
import itertools
import numpy as np


class CyclicGroup:
    """Z_p under addition mod p. Elements are 0..p-1."""

    def __init__(self, p: int):
        self.p = p
        self.n = p
        self.name = f"zp{p}"
        a = np.arange(p)
        self.table = (a[:, None] + a[None, :]) % p

    def mul(self, a, b):
        return (a + b) % self.p


class SymmetricGroup:
    """S_k under composition. Elements indexed 0..k!-1 in lexicographic order of permutations.
    (g*h)(x) = g(h(x))  — apply h first, then g (matches Chughtai et al.)."""

    def __init__(self, k: int):
        self.k = k
        self.perms = np.array(list(itertools.permutations(range(k))))  # (n, k)
        self.n = len(self.perms)
        self.name = f"s{k}"
        index = {tuple(p): i for i, p in enumerate(self.perms)}
        self.table = np.zeros((self.n, self.n), dtype=np.int64)
        for i, g in enumerate(self.perms):
            for j, h in enumerate(self.perms):
                self.table[i, j] = index[tuple(g[h])]

    def mul(self, a, b):
        return self.table[a, b]


class TableTask:
    """Other operations on the numbers 0..p-1, for comparing what shapes the network builds (not all are groups):
        zp_sub   a - b mod p      (uses the same cyclic structure as addition)
        zp_copy  output a         (no interaction between a and b; no symmetry to exploit)
        zp_mul   a * b mod p on the numbers 1..p-1 (a cyclic group too, but its circle is ordered by the discrete
                 logarithm, not by the numbers' size). Token i means the number i + 1; identity (1) is index 0.
        zp_lin2  a + 2b mod p (Dec 3, observations (40b)): NOT a group operation (not associative, not symmetric), but
                 shifting a by g and b by h shifts the answer by g + 2h. `output_shift = True` tells src/defect.py to
                 twirl by shifting the answer (F[(a,b), s] = f(T(a,b) + s)) instead of by the group law."""

    def __init__(self, kind: str, p: int):
        self.p, self.name = p, f"{kind}{p}"
        a = np.arange(p)
        if kind == "zp_sub":
            self.n = p; self.table = (a[:, None] - a[None, :]) % p
        elif kind == "zp_copy":
            self.n = p; self.table = np.repeat(a[:, None], p, 1)
        elif kind == "zp_lin2":
            self.n = p; self.table = (a[:, None] + 2 * a[None, :]) % p; self.output_shift = True
        elif kind == "zp_mul":
            u = np.arange(1, p); self.n = p - 1; self.table = (u[:, None] * u[None, :]) % p - 1
        else:
            raise ValueError(kind)

    def mul(self, a, b):
        return self.table[a, b]


def make_group(kind: str, p: int = 113):
    if kind == "zp":
        return CyclicGroup(p)
    if kind in ("zp_sub", "zp_copy", "zp_mul", "zp_lin2"):
        return TableTask(kind, p)
    if kind == "s5":
        return SymmetricGroup(5)
    if kind == "s4":
        return SymmetricGroup(4)
    raise ValueError(kind)
