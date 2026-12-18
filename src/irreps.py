"""Matrix representations for the groups in this project, and a defect that asks whether the embedding carries one.

Why: the proposal's defect ("does the network's own R(g) satisfy R(g)R(h) = R(gh)?") was only computable on Z_p, where
R(g) is a 2x2 rotation read from one Fourier frequency. This file gives (1) the irreducible matrix representations of
S_k (so the same question can be asked on S5) and (2) a version of the defect that allows ANY matrix for R(g).
Numpy only (no torch), so it can be tested anywhere:  python tests/test_irreps.py

Subspaces ("where could a representation live?")
    Z_p   frequency k            the cos / sin functions of frequency k                         (2 functions)
    S_k   irreducible rep rho    its d x d matrix entries, as functions g -> rho(g)_ij          (d^2 functions)
  coefficient_basis(...) returns these as orthonormal columns Phi (n, d^2); Phi Phi^T projects a function on the
  group onto that subspace. power_shares = share of the (centered) embedding's power in each subspace.

Linear-action defect (generalizes src/defect.py defect_rep from rotations to any matrix, and from Z_p to any group)
    V (n, m): the embedding read in m weight-space directions (row h = element h).
    left action   fit, for every g, the matrix A(g) with  A(g) v_h ~ v_{gh}  for all h   (least squares; m^2 unknowns,
                  n*m equations, so it is overdetermined whenever m < n)
    right action  the same with v_{hg}
    residual      sum ||A(g) v_h - v_{gh}||^2 / sum ||v_{gh}||^2          (0 = the embedding moves linearly under g)
    defect        mean_{g,h} ||A(g)A(h) - A(gh)||_F^2 / mean_g ||A(g)||_F^2   (0 = those matrices multiply like the group)
  Random embedding: A(g) ~ small noise, so defect ~ 1 and residual ~ 1 - m/n. Exact representation: both 0.
  The two are not independent: residual 0 forces defect 0. Report both.
  Caveat (same as defect_rep): when the m directions are chosen from the subspace's content, the numbers are biased
  low; the value at step 0 (random weights) of the same run is the baseline to compare against.
"""
import itertools
import numpy as np


# ------------------------------------------------------------------------------------------- irreps of S_k (k = 4, 5)
def _perm_matrices(perms):
    n, k = perms.shape
    P = np.zeros((n, k, k))
    for i, g in enumerate(perms):
        P[i, g, np.arange(k)] = 1.0                       # P(g) e_j = e_{g(j)}, so P(g)P(h) = P(g o h)
    return P


def _restrict(T, B):
    """T (n, D, D) matrices, B (D, d) orthonormal basis of an invariant subspace -> (n, d, d)."""
    return np.einsum("ai,nab,bj->nij", B, T, B)


def _image_basis(Pm, tol=1e-8):
    U, S, _ = np.linalg.svd(Pm)
    return U[:, S > tol]


def _char_projector(T, chi, d):
    """Projector onto the part of the representation T that is made of copies of the irrep with character chi."""
    return (d / len(T)) * np.einsum("n,nij->ij", chi, T)


def _exterior_square(A):
    n, d, _ = A.shape; pairs = list(itertools.combinations(range(d), 2))
    out = np.zeros((n, len(pairs), len(pairs)))
    for a, (i, j) in enumerate(pairs):
        for b, (k, l) in enumerate(pairs):
            out[:, a, b] = A[:, i, k] * A[:, j, l] - A[:, i, l] * A[:, j, k]
    return out


def _symmetric_square(A):
    n, d, _ = A.shape; basis = []
    for i in range(d):
        for j in range(i, d):
            B = np.zeros((d, d))
            if i == j: B[i, i] = 1.0
            else: B[i, j] = B[j, i] = 2 ** -0.5
            basis.append(B)
    basis = np.array(basis)                                # (D, d, d), orthonormal symmetric matrices
    return np.einsum("aij,nik,bkl,njl->nab", basis, A, basis, A)   # <B_a, A B_b A^T>


def symmetric_group_irreps(perms):
    """All irreducible real orthogonal representations of S_k for k = 4 or 5.
    perms: (n, k) permutations in the order used by groups.SymmetricGroup. Returns {name: (n, d, d)}."""
    n, k = perms.shape
    assert k in (4, 5), "irreps are built for S4 and S5"
    P = _perm_matrices(perms)
    sign = np.round(np.linalg.det(P))
    ones = np.ones((k, 1)) / k ** 0.5
    Q = _image_basis(np.eye(k) - ones @ ones.T)            # (k, k-1): the complement of the all-ones vector
    std = _restrict(P, Q)                                  # standard representation, dimension k - 1
    out = {"trivial": np.ones((n, 1, 1)), "sign": sign[:, None, None].copy(), "standard": std,
           "standard x sign": std * sign[:, None, None]}
    chi_std = np.trace(std, axis1=1, axis2=2)
    sym2 = _symmetric_square(std)                          # = trivial + standard + (one more irrep)
    rest = np.eye(sym2.shape[1]) - _char_projector(sym2, np.ones(n), 1) - _char_projector(sym2, chi_std, k - 1)
    extra = _restrict(sym2, _image_basis(rest))
    if k == 5:
        out["5-dim"] = extra; out["5-dim x sign"] = extra * sign[:, None, None]
        out["6-dim"] = _exterior_square(std)
    else:                                                  # S4: irreps of dimension 1, 1, 2, 3, 3
        out["2-dim"] = extra
    return out


def check_irreps(irreps, table, tol=1e-8):
    """Raises if any is not a representation, if two are equivalent / one is reducible, or if the list is incomplete."""
    n = table.shape[0]; chars = {}
    for name, R in irreps.items():
        err = np.abs(np.einsum("gij,hjk->ghik", R, R) - R[table]).max()
        assert err < tol, f"{name}: not a homomorphism (max error {err:.2e})"
        chars[name] = np.trace(R, axis1=1, axis2=2)
    names = list(irreps)
    for a in names:
        for b in names:
            ip = float(chars[a] @ chars[b]) / n
            assert abs(ip - (a == b)) < 1e-6, f"characters of {a} and {b}: inner product {ip:.3f}"
    assert sum(R.shape[1] ** 2 for R in irreps.values()) == n, "sum of d^2 is not the group order: an irrep is missing"
    return True


# ------------------------------------------------------------------------------------------------ subspaces and power
def coefficient_basis(R):
    """R (n, d, d) irreducible orthogonal rep -> Phi (n, d^2), orthonormal columns g -> sqrt(d/n) rho(g)_ij."""
    n, d, _ = R.shape
    return R.reshape(n, d * d) * (d / n) ** 0.5


def subspaces(group):
    """{name: Phi (n, r)} for every non-trivial subspace: Fourier frequencies for Z_p, irreps for S_k."""
    n = group.n
    if hasattr(group, "perms"):
        irr = symmetric_group_irreps(group.perms); check_irreps(irr, group.table)
        return {k: coefficient_basis(R) for k, R in irr.items() if k != "trivial"}
    a = np.arange(n); out = {}
    for k in range(1, (n - 1) // 2 + 1):
        c, s = np.cos(2 * np.pi * k * a / n), np.sin(2 * np.pi * k * a / n)
        out[f"freq {k}"] = np.stack([c / np.linalg.norm(c), s / np.linalg.norm(s)], 1)
    return out


def power_shares(E, subs):
    """Share of the centered embedding's power in each subspace. E (n, d)."""
    Ec = E - E.mean(0, keepdims=True); tot = max(np.sum(Ec ** 2), 1e-12)
    return {k: float(np.sum((Phi.T @ Ec) ** 2) / tot) for k, Phi in subs.items()}


def subspace_coordinates(E, Phi, m=None):
    """The embedding read in the m weight-space directions that carry this subspace (m = its dimension by default).
    Same idea as defect.plane_coordinates: the subspace only chooses the DIRECTIONS; the actual embedding is read
    along them, so content that does not belong to the representation survives and is counted."""
    Ec = E - E.mean(0, keepdims=True)
    _, _, Vt = np.linalg.svd(Phi @ (Phi.T @ Ec), full_matrices=False)
    m = Phi.shape[1] if m is None else m
    return Ec @ Vt[:m].T


def principal_coordinates(E, m):
    """Basis-free alternative: the embedding's own top-m principal coordinates (no group knowledge used)."""
    Ec = E - E.mean(0, keepdims=True)
    U, S, _ = np.linalg.svd(Ec, full_matrices=False)
    return U[:, :m] * S[:m]


# -------------------------------------------------------------------------------------------- the linear-action defect
def linear_action_defect(V, table, side="left"):
    """V (n, m) coordinates, table (n, n) with table[g, h] = g*h. Returns (defect, residual). See the module docstring."""
    n, m = V.shape
    target = V[table] if side == "left" else V[table.T]    # [g, h] = v_{gh} (left)  or  v_{hg} (right)
    At = np.einsum("mh,ghk->gmk", np.linalg.pinv(V), target)        # A(g)^T: V A(g)^T ~ target[g]
    res = float(np.sum((np.einsum("hm,gmk->ghk", V, At) - target) ** 2) / max(np.sum(target ** 2), 1e-12))
    A = np.transpose(At, (0, 2, 1))
    num = 0.0
    for g in range(n):                                     # one g at a time keeps memory small (S5: 120 x 36 x 36)
        # left:  A(g)A(h) v_x = v_{ghx}            -> A(g)A(h) should equal A(gh)
        # right: A(h)A(g) v_x = v_{xgh}            -> A(h)A(g) should equal A(gh)
        prod = A[g] @ A if side == "left" else A @ A[g]    # stacked over h
        num += np.sum((prod - A[table[g]]) ** 2)
    return float(num / n / max(np.sum(A ** 2), 1e-12)), res
