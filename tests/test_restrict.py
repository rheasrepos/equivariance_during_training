"""Run BEFORE the frequency-restriction queue:  python tests/test_restrict.py
Checks the Nov 17 restriction code (src/model.py Restriction, src/train.py options) on small Z_23 models, then does a
120-step training run per mode (in runs/_smoke_*, deleted afterwards). Takes about a minute."""
import os, shutil, subprocess, sys
import torch
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from model import make_model

p = 23; x = torch.tensor([[a, b, p] for a in range(p) for b in range(p)])


def spectrum(E):
    """power per Fourier frequency 0..p//2 of the number embeddings E (p, d)."""
    F = torch.fft.rfft(E.double(), dim=0); return (F.abs() ** 2).sum(1)


def check_models():
    base = dict(model="transformer", seed=0, embed_freqs="3,5")
    for kind in ("transformer", "mlp"):
        # hard: the embedding the network uses has only frequencies 0, 3, 5
        m = make_model(kind, p, {**base, "model": kind, "restrict": "hard", "restrict_readout": True}).eval()
        W = m.embed.weight if kind == "transformer" else m.embed_a.weight
        used = m.restrict.embed(W, p)[:p]
        s = spectrum(used); s = s / s.max()
        assert (s[[1, 2, 4, 6, 7, 8, 9, 10, 11]] < 1e-8).all() and s[3] > 1e-4 and s[5] > 1e-4, f"{kind} hard: {s}"
        U = m.restrict.unembed(m.unembed.weight); s2 = spectrum(U); s2 = s2 / s2.max()
        assert (s2[[1, 2, 4, 6, 7]] < 1e-8).all(), f"{kind} readout: {s2}"
        m(x)                                                            # forward runs
        # fdrop: identity at evaluation; random in training, but never touches allowed frequencies
        m = make_model(kind, p, {**base, "model": kind, "restrict": "fdrop", "restrict_strength": 0.5})
        W = m.embed.weight if kind == "transformer" else m.embed_a.weight
        m.eval(); assert torch.allclose(m.restrict.embed(W, p), W)
        m.train(); torch.manual_seed(1); Wd = m.restrict.embed(W, p)[:p]
        P = make_model(kind, p, {**base, "model": kind, "restrict": "hard"}).restrict.P
        assert torch.allclose(P @ Wd, P @ W[:p], atol=1e-5), f"{kind} fdrop changed an allowed frequency"
        # gate: drops only the marked neurons, only in training
        m = make_model(kind, p, {**base, "model": kind, "restrict": "gate", "restrict_strength": 0.5})
        h = torch.ones(4, 10); m.restrict.untuned = torch.tensor([True] * 5 + [False] * 5)
        m.eval(); assert torch.equal(m.restrict.neurons(h), h)
        m.train(); out = m.restrict.neurons(h)
        assert torch.equal(out[:, 5:], h[:, 5:]) and set(out[:, :5].unique().tolist()) <= {0.0, 2.0}
        # random-subspace control: an 11-dim (here 5-dim) subspace that is not made of frequencies
        m = make_model(kind, p, {"model": kind, "seed": 0, "embed_subspace_dim": 5}).eval()
        assert abs(float(torch.trace(m.restrict.P)) - 5) < 1e-4
        # restrict_until: analyses (no _training flag) see NO restriction
        m = make_model(kind, p, {**base, "model": kind, "restrict": "hard", "restrict_until": 10})
        assert not m.restrict.active
        m = make_model(kind, p, {**base, "model": kind, "restrict": "hard", "restrict_until": 10, "_training": True})
        assert m.restrict.active
    print("model checks passed")


def smoke_runs():
    common = ["--group", "zp", "--p", str(p), "--steps", "120", "--seed", "0"]
    cases = {"hard": ["--embed_freqs", "3,5", "--restrict", "hard", "--restrict_readout"],
             "soft": ["--embed_freqs", "3,5", "--restrict", "soft", "--restrict_strength", "1"],
             "fdrop": ["--embed_freqs", "3,5", "--restrict", "fdrop", "--restrict_strength", "0.5"],
             "gate": ["--embed_freqs", "3,5", "--restrict", "gate", "--restrict_strength", "0.5", "--gate_every", "50"],
             "rsub": ["--embed_subspace_dim", "5"],
             "until": ["--embed_freqs", "3,5", "--restrict", "hard", "--restrict_until", "60"]}
    for model in ("transformer", "mlp"):
        for name, extra in cases.items():
            run = f"_smoke_{model}_{name}"
            r = subprocess.run([sys.executable, os.path.join(ROOT, "src", "train.py"), *common, "--model", model, *extra, "--name", run],
                               capture_output=True, text=True)
            shutil.rmtree(os.path.join(ROOT, "runs", run), ignore_errors=True)
            assert r.returncode == 0, f"{model} {name} failed:\n{r.stderr[-2000:]}"
            print(f"  {model:11s} {name:6s} ok   last line: {r.stdout.strip().splitlines()[-1][:90]}")
    print("smoke runs passed")


if __name__ == "__main__":
    check_models(); smoke_runs(); print("all passed")
