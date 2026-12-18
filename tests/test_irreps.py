"""Run: python tests/test_irreps.py   - checks the S4 / S5 irreps and that the linear-action defect returns
~0 for an embedding built from a representation and ~1 for a random one (numpy only)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from groups import make_group
from irreps import (symmetric_group_irreps, check_irreps, coefficient_basis, subspaces, power_shares,
                    subspace_coordinates, principal_coordinates, linear_action_defect)


def test_irreps():
    for name, dims in (("s4", [1, 1, 2, 3, 3]), ("s5", [1, 1, 4, 4, 5, 5, 6])):
        G = make_group(name); irr = symmetric_group_irreps(G.perms)
        assert check_irreps(irr, G.table)
        assert sorted(R.shape[1] for R in irr.values()) == dims, name
        for R in irr.values():                                   # orthogonal matrices
            assert np.abs(np.einsum("gij,gkj->gik", R, R) - np.eye(R.shape[1])).max() < 1e-8
        Phi = np.concatenate([coefficient_basis(R) for R in irr.values()], 1)   # all coefficient functions together
        assert np.abs(Phi.T @ Phi - np.eye(G.n)).max() < 1e-8, "coefficient functions are not an orthonormal basis"
    print("irreps of S4 and S5: homomorphisms, orthogonal, characters orthonormal, sum d^2 = |G|")


def cases(name, key, d_model=128, noise=0.05, seed=0):
    rng = np.random.default_rng(seed); G = make_group(name) if name != "zp" else make_group("zp", 23)
    subs = subspaces(G); Phi = subs[key]; r = Phi.shape[1]; n = G.n
    ideal = Phi @ rng.standard_normal((r, d_model)) * n ** 0.5 / r ** 0.5 + noise * rng.standard_normal((n, d_model))
    rand = rng.standard_normal((n, d_model))
    out = {}
    for lab, E in (("ideal", ideal), ("random", rand)):
        V = subspace_coordinates(E, Phi); Vp = principal_coordinates(E, r)
        out[lab] = dict(share=power_shares(E, subs)[key], left=linear_action_defect(V, G.table, "left"),
                        right=linear_action_defect(V, G.table, "right"), pca_left=linear_action_defect(Vp, G.table, "left"))
    return out


def test_defect():
    for name, key in (("zp", "freq 5"), ("s4", "standard"), ("s5", "standard"), ("s5", "6-dim")):
        o = cases(name, key)
        for lab in ("ideal", "random"):
            r = o[lab]
            print(f"{name:3s} {key:9s} {lab:6s}: power share {r['share']:.2f} | left defect / residual {r['left'][0]:.3f} / {r['left'][1]:.3f}"
                  f" | right {r['right'][0]:.3f} / {r['right'][1]:.3f} | top-PCA coordinates, left {r['pca_left'][0]:.3f} / {r['pca_left'][1]:.3f}")
        assert o["ideal"]["left"][0] < 0.05 and o["ideal"]["right"][0] < 0.05 and o["ideal"]["pca_left"][0] < 0.05
        assert o["random"]["pca_left"][0] > 0.5, "random embedding should score high in its own principal coordinates"


if __name__ == "__main__":
    test_irreps(); test_defect(); print("all passed")
