"""Models.

Transformer (Nanda et al. 2023 by default): d_model=128, 4 heads, d_mlp=512, ReLU, no LayerNorm, learned positional
embeddings, readout from the last ('=') position. n_layers >= 1 attention+MLP blocks.
MLP (Chughtai et al.): embed a and b, concatenate, one hidden ReLU layer, unembed.

Sizes are set from the run's config (train.py arguments --d_model, --n_heads, --d_mlp, --n_layers for the transformer;
--d_embed, --d_hidden for the MLP). Missing values fall back to the defaults below, so older runs still load.

Parameter names for the FIRST transformer block (attn, mlp_in, mlp_out) are unchanged from the original 1-layer
model; extra blocks live in `more_blocks`. That keeps every existing checkpoint loadable.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULTS = dict(d_model=128, n_heads=4, d_mlp=512, n_layers=1, d_embed=128, d_hidden=512)


def frequency_projector(p, freqs):
    """(p, p) orthogonal projector onto functions of the number a that use only the constant and the given Fourier
    frequencies k (cos and sin of 2 pi k a / p). Applied along the token axis of the number embeddings, it allows the
    embedding to use ONLY those frequencies (README Nov 17: "--embed_freqs")."""
    a = torch.arange(p, dtype=torch.float64)
    cols = [torch.ones(p, dtype=torch.float64)]
    for k in freqs:
        cols += [torch.cos(2 * math.pi * k * a / p), torch.sin(2 * math.pi * k * a / p)]
    Q, _ = torch.linalg.qr(torch.stack(cols, 1))
    return (Q @ Q.T).float()


def _parse_freqs(v):
    if v is None or v == "": return None
    return [int(x) for x in str(v).split(",")] if not isinstance(v, (list, tuple)) else [int(x) for x in v]


def random_subspace_projector(p, dim, seed):
    """(p, p) projector onto the constant plus (dim - 1) random directions orthogonal to it: the CONTROL for
    frequency_projector with the same dimension (5 frequencies -> dim 11), but not made of frequencies."""
    g = torch.Generator().manual_seed(int(seed))
    M = torch.cat([torch.ones(p, 1, dtype=torch.float64), torch.randn(p, dim - 1, generator=g, dtype=torch.float64)], 1)
    Q, _ = torch.linalg.qr(M)
    return (Q @ Q.T).float()


def fourier_columns(p):
    """Orthonormal real Fourier basis (p, p) and, for each column, its frequency (0 = constant)."""
    a = torch.arange(p, dtype=torch.float64); cols, fr = [torch.ones(p, dtype=torch.float64) / p ** 0.5], [0]
    for k in range(1, (p - 1) // 2 + 1):
        for f in (torch.cos, torch.sin):
            v = f(2 * math.pi * k * a / p); cols.append(v / v.norm()); fr.append(k)
    return torch.stack(cols, 1).float(), torch.tensor(fr)


class Restriction(nn.Module):
    """How the number embeddings (and optionally the readout) are limited to an ALLOWED set (Nov 17 design, decided
    with Rhea; see notes/design-freq-restriction.md). Built from the run's config, so analyses rebuild it too.
      allowed set   --embed_freqs k1,..,k5 (Fourier frequencies + constant) or --embed_subspace_dim d (random control)
      mode          hard  : project onto the allowed set in every forward pass (+ train.py re-projects stored weights)
                    soft  : no projection; train.py adds nu * (share of embedding power outside the allowed set)
                    fdrop : Fourier dropout - in training, each NON-allowed frequency component of the embedding is
                            zeroed with probability p (inverted scaling); nothing at evaluation
                    gate  : online frequency-gated neuron dropout - train.py marks neurons not tuned to an allowed
                            frequency every few hundred steps; in training they are dropped with probability p
      readout       hard mode only: also project the unembedding (rows = answers) onto the allowed set
      until         restriction active only for steps < until (train.py switches it off); analyses then see none"""

    def __init__(self, p, cfg):
        super().__init__()
        cfg = cfg or {}
        fr = _parse_freqs(cfg.get("embed_freqs")); dim = cfg.get("embed_subspace_dim")
        self.mode = cfg.get("restrict") or ("hard" if (fr or dim) else None)
        self.readout = bool(cfg.get("restrict_readout")); self.strength = float(cfg.get("restrict_strength") or 0.0)
        self.active = self.mode is not None and not (cfg.get("restrict_until") and not cfg.get("_training"))
        if fr: P = frequency_projector(p, fr)
        elif dim: P = random_subspace_projector(p, int(dim), cfg.get("embed_subspace_seed") or 200 + int(cfg.get("seed") or 0))
        else: P = None
        self.register_buffer("P", P, persistent=False)
        self.freqs = fr
        if self.mode == "fdrop":
            B, cf = fourier_columns(p); allowed = torch.zeros(len(cf), dtype=torch.bool)
            allowed[cf == 0] = True
            for k in fr: allowed[cf == k] = True
            self.register_buffer("B", B, persistent=False); self.register_buffer("col_freq", cf, persistent=False)
            self.register_buffer("allowed_cols", allowed, persistent=False)
        self.untuned = None                                   # gate mode: bool (n_neurons,), set by train.py

    def embed(self, W, n):
        """W: embedding weight (n_rows, d); the first n rows are the numbers."""
        if not self.active or self.mode in (None, "soft", "gate"): return W
        if self.mode == "hard": return torch.cat([self.P @ W[:n], W[n:]], 0)
        if self.mode == "fdrop" and self.training:
            nf = int(self.col_freq.max()) + 1                 # one coin per frequency (its cos and sin together)
            keep_f = (torch.rand(nf, device=W.device) >= self.strength).float() / (1 - self.strength)
            keep = torch.where(self.allowed_cols, torch.ones_like(keep_f[self.col_freq]), keep_f[self.col_freq])
            Wn = self.B @ (keep[:, None] * (self.B.T @ W[:n]))
            return torch.cat([Wn, W[n:]], 0)
        return W

    def unembed(self, W):
        """W: unembedding weight (n_answers, d)."""
        return self.P @ W if (self.active and self.mode == "hard" and self.readout) else W

    def neurons(self, h):
        """h (..., n_neurons) activations; gate mode, training only."""
        if not (self.active and self.mode == "gate" and self.training and self.untuned is not None): return h
        u = self.untuned.to(h.device)
        keep = torch.where(u, (torch.rand(u.shape, device=h.device) >= self.strength).float() / (1 - self.strength),
                           torch.ones(u.shape, device=h.device))
        return h * keep


class Block(nn.Module):
    """One attention + MLP block (residual, no LayerNorm)."""
    def __init__(self, d_model, n_heads, d_mlp):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, bias=False, batch_first=True)
        self.mlp_in = nn.Linear(d_model, d_mlp)
        self.mlp_out = nn.Linear(d_mlp, d_model)

    def forward(self, h, mask):
        a, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        h = h + a
        neurons = F.relu(self.mlp_in(h))
        return h + self.mlp_out(neurons), neurons


class Transformer(nn.Module):
    def __init__(self, n_vocab, d_model=128, n_heads=4, d_mlp=512, n_layers=1, n_ctx=3, embed_freqs=None, n_extra=1):
        super().__init__()
        self.n_vocab = n_vocab
        self.restrict = Restriction(n_vocab, embed_freqs)      # not saved in checkpoints: rebuilt from the run's config
        self.embed = nn.Embedding(n_vocab + n_extra, d_model)  # extra tokens: '=' (and '+', '-' for --op_token runs)
        self.pos = nn.Parameter(torch.randn(n_ctx, d_model) * 0.02)
        first = Block(d_model, n_heads, d_mlp)                 # kept as top-level attributes for checkpoint compatibility
        self.attn, self.mlp_in, self.mlp_out = first.attn, first.mlp_in, first.mlp_out
        self.more_blocks = nn.ModuleList([Block(d_model, n_heads, d_mlp) for _ in range(n_layers - 1)])
        self.unembed = nn.Linear(d_model, n_vocab, bias=False)
        self.n_ctx, self.n_layers = n_ctx, n_layers

    def forward(self, x, return_hidden=False):
        h = F.embedding(x, self.restrict.embed(self.embed.weight, self.n_vocab)) + self.pos[: x.shape[1]]
        mask = torch.triu(torch.ones(x.shape[1], x.shape[1], dtype=torch.bool, device=x.device), 1)
        a, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        h = h + a
        neurons = self.restrict.neurons(F.relu(self.mlp_in(h)))
        h = h + self.mlp_out(neurons)
        for blk in self.more_blocks:
            h, neurons = blk(h, mask)
        logits = F.linear(h[:, -1], self.restrict.unembed(self.unembed.weight))
        if return_hidden:
            return logits, dict(resid_final=h[:, -1], neurons=neurons[:, -1])
        return logits


OneLayerTransformer = Transformer   # old name, kept so older notes/code still make sense


class MLP(nn.Module):
    def __init__(self, n_vocab, d_embed=128, d_hidden=512, embed_freqs=None, activation="relu"):
        super().__init__()
        self.n_vocab = n_vocab
        self.act = torch.sin if activation == "sin" else F.relu     # Nov 24: --activation sin (Huang & Li 2025)
        self.restrict = Restriction(n_vocab, embed_freqs)
        self.embed_a = nn.Embedding(n_vocab, d_embed)
        self.embed_b = nn.Embedding(n_vocab, d_embed)
        self.hidden = nn.Linear(2 * d_embed, d_hidden)
        self.unembed = nn.Linear(d_hidden, n_vocab, bias=False)

    def forward(self, x, return_hidden=False):
        ea = F.embedding(x[:, 0], self.restrict.embed(self.embed_a.weight, self.n_vocab))
        eb = F.embedding(x[:, 1], self.restrict.embed(self.embed_b.weight, self.n_vocab))
        neurons = self.restrict.neurons(self.act(self.hidden(torch.cat([ea, eb], -1))))
        logits = F.linear(neurons, self.restrict.unembed(self.unembed.weight))
        if return_hidden:
            return logits, dict(neurons=neurons)
        return logits


class RotationModule(nn.Module):
    """Nov 24 (modular-learner experiment, decided with Rhea): the rotation circuit built in, only the readout learned.
    Each number a is the fixed point (cos w_k a, sin w_k a) for the given frequencies k (embed_a = embed_b, frozen).
    The two rotations are multiplied exactly (angle addition):
        cos w(a+b) = cos wa cos wb - sin wa sin wb,   sin w(a+b) = sin wa cos wb + cos wa sin wb
    giving 2K features; a learned linear readout (no bias) maps them to the n_vocab logits. return_hidden gives the
    2K features as 'neurons'."""
    def __init__(self, n_vocab, freqs):
        super().__init__()
        self.n_vocab = n_vocab
        self.restrict = Restriction(n_vocab, None)
        fr = _parse_freqs(freqs)
        if not fr: raise ValueError("model 'module' needs --module_freqs")
        a = torch.arange(n_vocab, dtype=torch.float64); cols = []
        for k in fr: cols += [torch.cos(2 * math.pi * k * a / n_vocab), torch.sin(2 * math.pi * k * a / n_vocab)]
        T = torch.stack(cols, 1).float()
        self.embed_a = nn.Embedding(n_vocab, T.shape[1]); self.embed_b = nn.Embedding(n_vocab, T.shape[1])
        with torch.no_grad(): self.embed_a.weight.copy_(T); self.embed_b.weight.copy_(T)
        self.embed_a.weight.requires_grad_(False); self.embed_b.weight.requires_grad_(False)
        self.unembed = nn.Linear(T.shape[1], n_vocab, bias=False)

    def forward(self, x, return_hidden=False):
        ea, eb = self.embed_a(x[:, 0]), self.embed_b(x[:, 1])
        ca, sa, cb, sb = ea[:, 0::2], ea[:, 1::2], eb[:, 0::2], eb[:, 1::2]
        feat = torch.stack([ca * cb - sa * sb, sa * cb + ca * sb], -1).flatten(1)   # (batch, 2K): cos, sin of w_k(a+b)
        logits = self.unembed(feat)
        if return_hidden:
            return logits, dict(neurons=feat)
        return logits


def make_model(kind, n_vocab, cfg=None):
    """cfg: the run's config dict (or None for defaults). Only the size keys are read."""
    s = {k: (cfg or {}).get(k, v) if (cfg or {}).get(k) is not None else v for k, v in DEFAULTS.items()}
    ef = cfg                                                  # the Restriction reads its settings from the whole config
    if kind == "transformer":
        op = (cfg or {}).get("op_token")                     # Nov 20: 'a op b =' inputs need 4 positions and 2 more tokens
        return Transformer(n_vocab, s["d_model"], s["n_heads"], s["d_mlp"], s["n_layers"], embed_freqs=ef,
                           n_ctx=4 if op else 3, n_extra=3 if op else 1)
    if kind == "module":
        return RotationModule(n_vocab, (cfg or {}).get("module_freqs"))
    return MLP(n_vocab, s["d_embed"], s["d_hidden"], embed_freqs=ef, activation=(cfg or {}).get("activation") or "relu")


def size_label(cfg):
    """Short text for tables, e.g. 'd128 L1' or 'h512'."""
    s = {k: cfg.get(k) or v for k, v in DEFAULTS.items()}
    if cfg.get("model") == "module": return f"module k={cfg.get('module_freqs')}"
    return f"d{s['d_model']} L{s['n_layers']}" if cfg.get("model") == "transformer" else f"h{s['d_hidden']}" + ("" if cfg.get("activation") in (None, "relu") else f" {cfg['activation']}")
