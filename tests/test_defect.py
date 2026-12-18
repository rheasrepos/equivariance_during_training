"""Run: python tests/test_defect.py   (or: python -m pytest tests/test_defect.py)  — checks the defect can return ~0 (ideal net) and ~1 (nonsense net)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from defect import fourier_basis, plane_coordinates, rotations_from, defect_rep, defect_comp, equivariance_defect


def ideal_case(p=23, k=5, d=16, noise=0.05, seed=0):
    rng = np.random.default_rng(seed); w = 2 * np.pi * k / p; a = np.arange(p); B = fourier_basis(p)[k - 1]
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    E = np.stack([np.cos(w * a), np.sin(w * a)], 1) @ Q[:2] + noise * rng.standard_normal((p, d))
    g, h = np.meshgrid(a, a, indexing="ij")
    L = np.cos(w * ((g.ravel() + h.ravel())[:, None] - a[None, :]))        # l_c(g,h) = cos(w(g+h-c))
    V, _ = plane_coordinates(E, B); R, _, _ = rotations_from(V)
    eq, M, cert, _ = equivariance_defect(L, p, np.arange(p * p))
    return defect_rep(R, p), defect_comp(L @ B, R, np.arange(p * p)), eq, cert


def nonsense_case(p=23, k=5, d=16, seed=0):
    rng = np.random.default_rng(seed); B = fourier_basis(p)[k - 1]
    E = rng.standard_normal((p, d)); L = rng.standard_normal((p * p, p))
    V, _ = plane_coordinates(E, B); R, _, _ = rotations_from(V)
    eq, M, cert, _ = equivariance_defect(L, p, np.arange(p * p))
    return defect_rep(R, p), defect_comp(L @ B, R, np.arange(p * p)), eq, cert


def nonabelian_case(seed=0):
    """S4: logits f(z|x,y) = g(x^{-1} z y^{-1}) with g peaked at identity -> exactly bi-equivariant.
    Then the same logits with rows shuffled across pairs -> not equivariant."""
    from groups import make_group
    G = make_group("s4"); n = G.n; T = G.table; rng = np.random.default_rng(seed)
    inv = np.argmax(T == 0, axis=1)                                   # inv[x]: T[x, inv[x]] = identity
    g = rng.standard_normal(n); g[0] = 10.0
    x, y = np.divmod(np.arange(n * n), n); z = np.arange(n)
    L = g[T[T[inv[x][:, None], z[None, :]], inv[y][:, None]]]       # g(x^-1 z y^-1)
    eq1, _, c1, _ = equivariance_defect(L, n, np.arange(n * n), table=T)
    eq2, _, c2, _ = equivariance_defect(L[rng.permutation(n * n)], n, np.arange(n * n), table=T)
    return eq1, c1, eq2, c2


def penalty_matches_defect(p=23, seed=0):
    """train.sym_defect (the differentiable training penalty) must equal defect.equivariance_defect on the same pairs."""
    import torch
    from train import sym_defect
    from defect import twirl_index
    rng = np.random.default_rng(seed); L = rng.standard_normal((p * p, p)); pairs = rng.choice(p * p, 200, replace=False)
    a_ = np.arange(p); T = (a_[:, None] + a_[None, :]) % p
    d_train = sym_defect(torch.tensor(L[pairs]), torch.tensor(twirl_index(T)[pairs])).item()
    d_eval, _, _, _ = equivariance_defect(L, p, pairs, fit_pairs=pairs)
    return d_train, d_eval


def headline_path_case(p=23, noise=2.0, train_frac=0.3, seed=0):
    """The path every reported number uses: template fitted on TRAIN pairs, defect and certificate scored on TEST pairs.
    Logits = ideal equivariant logits + noise. Returns (defect on test, certified on test, accuracy on test, margin M)."""
    rng = np.random.default_rng(seed); a = np.arange(p)
    g, h = np.meshgrid(a, a, indexing="ij"); d = (g.ravel() + h.ravel())[:, None] - a[None, :]
    ideal = sum(np.cos(2 * np.pi * f * d / p) for f in range(1, p // 2 + 1))    # (p-1)/2 at the answer, -1/2 elsewhere
    L = ideal + noise * rng.standard_normal((p * p, p))
    perm = rng.permutation(p * p); tr, te = perm[: int(train_frac * p * p)], perm[int(train_frac * p * p):]
    eq, M, cert, _ = equivariance_defect(L, p, te, fit_pairs=tr)
    acc = float(np.mean(np.argmax(L[te], 1) == ((g.ravel() + h.ravel()) % p)[te]))
    return eq, cert, acc, M


def test_ideal(): r, c, e, ce = ideal_case(); assert r < 0.05 and c < 0.05 and e < 0.01 and ce > 0.99, (r, c, e, ce)


def test_nonsense(): r, c, e, ce = nonsense_case(); assert c > 0.8 and e > 0.8 and ce < 0.05, (r, c, e, ce)


def test_nonabelian():
    e1, c1, e2, c2 = nonabelian_case(); assert e1 < 1e-9 and c1 == 1.0 and e2 > 0.5 and c2 < 0.5, (e1, c1, e2, c2)


def test_penalty_matches_defect(): dt, de = penalty_matches_defect(); assert abs(dt - de) < 1e-9, (dt, de)


def test_headline_path():
    """Train-fitted template on test pairs: near-ideal logits give a small defect; the certificate is SOUND
    (certified <= accuracy) at every noise level, and is exercised with a positive margin and a partial certificate."""
    eq, cert, acc, M = headline_path_case(noise=0.1); assert eq < 0.01 and cert > 0.99 and acc == 1.0, (eq, cert, acc)
    partial = 0
    for noise in (1.0, 2.0, 3.0, 4.0, 6.0, 10.0):
        for seed in range(10):
            eq, cert, acc, M = headline_path_case(noise=noise, seed=seed)
            assert cert <= acc + 1e-12, (noise, seed, cert, acc)
            partial += int(M > 0 and 0 < cert < 1)
    assert partial >= 5, partial          # the per-pair condition was really used, not only the M <= 0 shortcut


def test_output_shift_twirl_matches_group_twirl_for_addition():
    """Dec 3 (40b): the output-shift twirl used for zp_lin2 must reduce to the group twirl on addition mod p,
    and a perfect a + 2b network must have defect 0 under it."""
    import numpy as np
    from defect import equivariance_defect
    from groups import make_group
    rng = np.random.default_rng(0); p = 13; a = np.arange(p); T = (a[:, None] + a[None, :]) % p
    L = rng.normal(size=(p * p, p)); pairs = np.arange(p * p)
    assert np.isclose(equivariance_defect(L, p, pairs, table=T)[0], equivariance_defect(L, p, pairs, table=T, output_shift=True)[0])
    G = make_group("zp_lin2", p); perfect = 10.0 * np.eye(p)[G.table.ravel()]
    assert equivariance_defect(perfect, p, pairs, table=G.table, output_shift=True)[0] < 1e-12


if __name__ == "__main__":
    r, c, e, ce = ideal_case();    assert r < 0.05 and c < 0.05 and e < 0.01 and ce > 0.99, (r, c, e, ce)
    print(f"ideal     rep={r:.4f} comp={c:.4f} eq={e:.4f} certified={ce:.2f}  ok")
    r, c, e, ce = nonsense_case(); assert c > 0.8 and e > 0.8 and ce < 0.05, (r, c, e, ce)
    print(f"nonsense  rep={r:.4f} comp={c:.4f} eq={e:.4f} certified={ce:.2f}  ok")
    e1, c1, e2, c2 = nonabelian_case(); assert e1 < 1e-9 and c1 == 1.0 and e2 > 0.5 and c2 < 0.5, (e1, c1, e2, c2)
    print(f"S4 bi-equivariant eq={e1:.1e} certified={c1:.2f}; shuffled eq={e2:.3f} certified={c2:.2f}  ok")
    dt, de = penalty_matches_defect(); assert abs(dt - de) < 1e-9, (dt, de)
    print(f"training penalty = measured defect ({dt:.4f})  ok")
    test_headline_path(); print("headline path (train-fitted template, test pairs; certified <= accuracy)  ok")
    test_output_shift_twirl_matches_group_twirl_for_addition(); print("output-shift twirl = group twirl on addition  ok")
