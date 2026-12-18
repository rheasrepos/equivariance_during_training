"""Train on a group-operation task with weight decay; save checkpoints and per-example trajectories.

Outputs in runs/<name>/:
    config.json
    ckpt_<step>.pt            model state_dict at each checkpoint
    metrics.npz               step, train_loss, test_loss, train_acc, test_acc, sym_defect_train,
                              topk_freq_share (embeddings), output_topk_share, neuron_topk_share
    trajectories.npz          per-example loss and margin at every checkpoint:
                              loss_train (T, n_train), margin_train, loss_test, margin_test
                              -> used for Toneva-style 'first learned / forgotten' analysis

Symmetry penalty (the symmetry-penalty experiment): --sym_penalty mu adds  mu * D_eq(train pairs)  to the cross-entropy,
where D_eq is the equivariance defect (src/defect.py). mu > 0 rewards symmetry, mu < 0 penalizes it.
--sym_target random is the control: same penalty, but the answers are lined up in a random order instead of by the
group operation, so it rewards "right answer high, the rest the same shape" without any group structure.
--sym_target flat_wrong is a third control: same strength, but it rewards all WRONG answers scoring the same
(wrong answers "just wrong", no arrangement among them). The logged sym-defect is still the true group defect for flat_wrong,
normalized, decisive and decisive_abs. For the CONTROL targets (random, relabeled, normalized_relabeled) the logged
column is measured against the control arrangement, not the group: use defect.npz (src/defect.py) for those runs.
--sym_target relabeled is a cleaner control: a valid cyclic symmetry of the same form, on randomly relabeled answers
(it rewards a consistent but WRONG arrangement of the wrong answers around the correct one).
--sym_target normalized and --sym_target decisive are the two fixes named in finding 90 (the plain defect counts
harmless deviations, and mu = -1 was gamed through them). normalized: each pair's wrong-answer margins with the pair's
own offset and scale removed (the same formula as src/robust_defect.py). decisive: only the margin between the correct
answer and the runner-up, spread across pairs (the same formula as src/q5_decisive_defect.py, template = this batch).
--sym_target normalized_relabeled is the control for the normalized penalty: the same scale-free defect, measured
against the relabeled arrangement instead of the group's (does penalizing ANY consistent arrangement block learning?).
--sym_until T turns that penalty off at step T (does the symmetric solution persist under plain training?).
--init_from runs/<name>/ckpt_<step>.pt starts from a saved network instead of a random one (fresh optimizer), and
--output_fourier_until T turns the output penalty off at step T. Together: start from a grokked network, block its
few-frequency output for T steps (does it un-grok?), then train normally (does the ability come back, and how fast?).
--fourier_penalty nu penalizes the MECHANISM instead: the share of the number embeddings' power in their top
--fourier_k frequencies. If the network still groks with that share pushed down, few-frequency rotations are not
necessary for generalization (it may spread over many frequencies, or move the structure to later layers - check).
It did move it: later layers can still read single frequencies cheaply. --neuron_fourier_penalty and
--output_fourier_penalty apply the same pressure to the hidden neurons and to the output scores (computed on all input
pairs, inputs only). The output cannot be rerouted around: if the network still groks under the output penalty, a
FEW-frequency solution is not necessary (every function of a + b is a sum of waves, so "uses waves" itself cannot be
tested this way - only "uses few of them").
"""
import argparse, json, os, subprocess, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
from groups import make_group
from data import make_dataset, make_op_dataset
from model import make_model
from defect import twirl_index


def checkpoint_steps(total, dense_until=2000):
    """Dense early (every 50), then log-spaced, so the transition is well sampled wherever it lands."""
    early = list(range(0, min(dense_until, total) + 1, 50))
    late = np.unique(np.geomspace(dense_until, total, 150).astype(int)).tolist()
    return sorted(set(early + late + [total]))


@torch.no_grad()
def per_example(model, x, y):
    logits = model(x)
    loss = F.cross_entropy(logits, y, reduction="none")
    correct = logits.gather(1, y[:, None]).squeeze(1)
    other = logits.clone(); other.scatter_(1, y[:, None], -1e9)
    margin = correct - other.max(1).values
    acc = (margin > 0).float().mean().item()
    return loss.cpu().numpy(), margin.cpu().numpy(), loss.mean().item(), acc


def sym_defect(logits, idx):
    """Differentiable equivariance defect (same formula as defect.equivariance_defect, on the pairs in this batch).
    logits (m, n); idx (m, n) with idx[i, s] = the answer at offset s for pair i (column 0 = correct answer)."""
    Lc = logits - logits.mean(1, keepdim=True)              # center per pair
    Fm = Lc.gather(1, idx)                                   # scores lined up so the correct answer is column 0
    dev = Fm - Fm.mean(0, keepdim=True)                      # minus the template fbar (mean over pairs)
    return (dev ** 2).sum(1).mean() / ((Fm ** 2).sum(1).mean() + 1e-12)


def flat_wrong_defect(logits, idx):
    """Control for the symmetry reward: same normalization as sym_defect, but the target treats every wrong answer
    alike - share of the (centered) scores that is spread AMONG the wrong answers (0 = all wrong answers score the same).
    Column 0 of idx is the correct answer."""
    Lc = logits - logits.mean(1, keepdim=True)
    wrong = torch.ones_like(Lc, dtype=torch.bool).scatter_(1, idx[:, :1], False)
    W = Lc[wrong].view(Lc.shape[0], -1)
    return ((W - W.mean(1, keepdim=True)) ** 2).sum(1).mean() / ((Lc ** 2).sum(1).mean() + 1e-12)


def normalized_defect(logits, idx):
    """Scale-free equivariance defect (differentiable copy of robust_defect.normalized_defect, template = this batch).
    Margins correct - wrong, minus the pair's mean, divided by the pair's std: a change in the correct answer's score
    or a rescaling of a pair's scores cancels out."""
    Lc = logits - logits.mean(1, keepdim=True)
    Fm = Lc.gather(1, idx)
    M = Fm[:, :1] - Fm[:, 1:]
    M = M - M.mean(1, keepdim=True)
    z = M / (M.pow(2).mean(1, keepdim=True).sqrt() + 1e-8)
    dev = z - z.mean(0, keepdim=True)
    return (dev ** 2).sum(1).mean() / ((z ** 2).sum(1).mean() + 1e-12)


def decisive_defect(logits, idx):
    """Defect of the deciding scores only: m = correct score - best wrong score; spread of m across the pairs relative
    to its size, var(m) / mean(m^2). Always between 0 and 1 (0 = every pair has the same margin)."""
    Fm = logits.gather(1, idx)
    m = Fm[:, 0] - Fm[:, 1:].max(1).values
    return ((m - m.mean()) ** 2).mean() / ((m ** 2).mean() + 1e-12)


def decisive_abs_defect(logits, idx):
    """Fix for decisive_defect (Nov 16): var(m) / mean(m^2) has a barrier at margin 0 - a network whose margins are all
    equally NEGATIVE scores 0, and moving them toward 0 raises the loss, so run zp113_tf_symdec1_s0 got stuck at 0.1%
    TRAIN accuracy. Here the spread of the deciding margin is measured against the size of the scores instead:
    var(m) / mean over pairs and answers of the centered score squared. No barrier at 0; not capped at 1."""
    Lc = logits - logits.mean(1, keepdim=True)
    Fm = Lc.gather(1, idx)
    m = Fm[:, 0] - Fm[:, 1:].max(1).values
    return ((m - m.mean()) ** 2).mean() / ((Fm ** 2).mean() + 1e-12)


@torch.no_grad()
def project_embeddings(model):
    """--embed_freqs: also keep the STORED number embeddings inside the allowed frequencies (the forward pass already
    projects them; AdamW's per-coordinate steps would otherwise leak weight outside them). Then every analysis that reads
    the raw embedding weights sees the embedding the network actually uses."""
    R = model.restrict; P = R.P; p = P.shape[0]
    for name in ("embed", "embed_a", "embed_b"):
        if hasattr(model, name):
            W = getattr(model, name).weight; W[:p] = P @ W[:p]
    if R.readout: model.unembed.weight.copy_(P @ model.unembed.weight)


def outside_share(model):
    """Soft mode: share of the (centered) number embeddings' power OUTSIDE the allowed set (0 = all inside)."""
    P = model.restrict.P; p = P.shape[0]; tot, out = 0.0, 0.0
    for name in ("embed", "embed_a", "embed_b"):
        if hasattr(model, name):
            E = getattr(model, name).weight[:p]; E = E - E.mean(0, keepdim=True)
            tot = tot + (E ** 2).sum(); out = out + ((E - P @ E) ** 2).sum()
    return out / (tot + 1e-12)


@torch.no_grad()
def neuron_tuning(model, x_all, p):
    """For every neuron: its best single frequency k and the share of its activity (as a function of the pair (a, b))
    that frequency explains - the per-neuron version of neuron_topk_share (same waves: (k,0), (0,k), (k,k))."""
    _, h = model(x_all, return_hidden=True)
    H = h["neurons"]; H = H - H.mean(0, keepdim=True); m = H.shape[1]
    cos_b, sin_b = fourier_basis(p, H.device); cos_b, sin_b = cos_b / (p / 2) ** 0.5, sin_b / (p / 2) ** 0.5
    X = H.reshape(p, p, m); ones = torch.ones(1, p, device=H.device) / p ** 0.5
    Ca, Sa = torch.cat([ones, cos_b]), torch.cat([0 * ones, sin_b])
    XR = torch.einsum("ia,abm->ibm", Ca, X); XI = torch.einsum("ia,abm->ibm", Sa, X)
    P = (torch.einsum("jb,ibm->ijm", Ca, XR) ** 2 + torch.einsum("jb,ibm->ijm", Sa, XR) ** 2
         + torch.einsum("jb,ibm->ijm", Ca, XI) ** 2 + torch.einsum("jb,ibm->ijm", Sa, XI) ** 2)   # (F+1, F+1, m)
    F_ = cos_b.shape[0]; k = torch.arange(1, F_ + 1, device=H.device)
    per = P[k, 0] + P[0, k] + P[k, k]                                       # (F, m)
    total = P.sum((0, 1)) - P[0, 0] + 1e-12
    share, best = (per / total).max(0)
    return best + 1, share


def fourier_basis(p, device):
    """(F, p) cosine and sine rows for frequencies 1..(p-1)//2 (frequency 0 = the mean is left out)."""
    w = torch.arange(1, (p - 1) // 2 + 1, dtype=torch.float32)[:, None] * torch.arange(p, dtype=torch.float32)[None, :] * (2 * np.pi / p)
    return torch.cos(w).to(device), torch.sin(w).to(device)


def topk_fourier_share(model, p, basis, k):
    """Share of the number embeddings' (non-constant) power that sits in their k strongest frequencies.
    Near 1 = a few rotations (the Nanda/Chughtai mechanism); near k/F = power spread over all frequencies."""
    cos_b, sin_b = basis
    mats = [model.embed.weight[:p]] if hasattr(model, "embed") else [model.embed_a.weight[:p], model.embed_b.weight[:p]]
    share = 0.0
    for E in mats:
        power = ((cos_b @ E) ** 2 + (sin_b @ E) ** 2).sum(1)              # (F,) power per frequency, summed over dims
        share = share + torch.topk(power, k).values.sum() / (power.sum() + 1e-12)
    return share / len(mats)


def output_topk_share(model, x_all, basis, k):
    """Share of the centered output scores' power (over answers c, summed over every input pair) in the k strongest
    frequencies. Few-frequency (rotation) solutions -> near 1; a sharp one-hot-like score profile -> spread out."""
    cos_b, sin_b = basis
    L = model(x_all); L = L - L.mean(1, keepdim=True)
    power = ((L @ cos_b.T) ** 2 + (L @ sin_b.T) ** 2).sum(0)              # (F,)
    return torch.topk(power, k).values.sum() / (power.sum() + 1e-12)


def neuron_topk_share(model, x_all, p, basis, k):
    """Share of all hidden-neuron power (as functions of the pair (a, b)) in the k strongest frequencies, where a
    frequency's power counts every 2-D wave using only that frequency in a and/or b (as in src/weights_figure.py)."""
    cos_b, sin_b = basis                                                   # (F, p), each row has squared norm p/2
    cos_b, sin_b = cos_b / (p / 2) ** 0.5, sin_b / (p / 2) ** 0.5          # unit rows -> an orthonormal basis
    _, h = model(x_all, return_hidden=True)
    H = h["neurons"]; H = H - H.mean(0, keepdim=True); m = H.shape[1]
    X = H.reshape(p, p, m)
    # 1-D transforms along a and along b (cos and sin parts), frequencies 1..F; index 0 = constant
    ones = torch.ones(1, p, device=H.device) / p ** 0.5
    Ca, Sa = torch.cat([ones, cos_b]), torch.cat([0 * ones, sin_b])        # (F+1, p)
    XR = torch.einsum("ia,abm->ibm", Ca, X); XI = torch.einsum("ia,abm->ibm", Sa, X)   # transform over a
    RR = torch.einsum("jb,ibm->ijm", Ca, XR); RI = torch.einsum("jb,ibm->ijm", Sa, XR)
    IR = torch.einsum("jb,ibm->ijm", Ca, XI); II = torch.einsum("jb,ibm->ijm", Sa, XI)
    P = (RR ** 2 + RI ** 2 + IR ** 2 + II ** 2).sum(-1)                    # (F+1, F+1) power, summed over neurons
    F_ = cos_b.shape[0]; per = []
    for kk in range(1, F_ + 1):                                            # (k,0), (0,k), (k,k) incl. both diagonals
        per.append(P[kk, 0] + P[0, kk] + P[kk, kk])
    per = torch.stack(per)
    total = P.sum() - P[0, 0]
    return torch.topk(per, k).values.sum() / (total + 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="zp"); ap.add_argument("--p", type=int, default=113)
    ap.add_argument("--model", default="transformer", choices=["transformer", "mlp", "module"],
                    help="module: fixed rotation input + exact product, only the readout learned (needs --module_freqs)")
    ap.add_argument("--activation", default="relu", choices=["relu", "sin"], help="MLP hidden activation (Nov 24)")
    ap.add_argument("--module_freqs", default=None, help="frequencies for --model module, e.g. 5 or 5,18,27,48,11")
    ap.add_argument("--train_frac", type=float, default=0.3)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--wd", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--name", required=True)
    ap.add_argument("--sym_penalty", type=float, default=0.0,
                    help="mu: add mu * (equivariance defect on train pairs) to the loss. mu > 0 rewards symmetry; "
                         "mu < 0 penalizes it. The plain defect is between 0 and 1; decisive_abs is NOT bounded by 1, so with mu < 0 the default --sym_cap 1.0 switches that penalty off whenever it exceeds 1")
    ap.add_argument("--sym_target", default="group", choices=["group", "random", "relabeled", "flat_wrong", "normalized", "decisive", "decisive_abs", "normalized_relabeled"],
                    help="group: slide scores by the true group operation (x s y). random: CONTROL - correct answer "
                         "still at offset 0, but the other answers in a fixed random order per pair (no group structure)")
    ap.add_argument("--sym_cap", type=float, default=1.0, help="optional cap on the defect when --sym_penalty < 0 (1.0 = no cap)")
    ap.add_argument("--sym_until", type=int, default=None,
                    help="apply the symmetry penalty only for steps < this, then train normally (does the solution persist?)")
    ap.add_argument("--fourier_penalty", type=float, default=0.0,
                    help="nu: add nu * (share of the number embeddings' power in their top --fourier_k frequencies) to the "
                         "loss. Blocks the rotation MECHANISM (few-frequency embeddings) rather than the output symmetry. Z_p only")
    ap.add_argument("--fourier_k", type=int, default=5, help="how many top frequencies the Fourier penalties count")
    ap.add_argument("--output_penalty_basis", default="fourier", choices=["fourier", "random"],
                    help="fourier: the output penalty blocks concentration in a few FREQUENCIES. random: CONTROL - the same "
                         "penalty in a random orthonormal basis (56 random planes), to check the block is about frequencies "
                         "and not about penalizing the output in general")
    # NOTE (Dec 2 review): this penalty runs the network on the swapped pair (b, a), which is often a TEST pair, so it
    # passes the train label to it. For comm runs only "clean" accuracy (swap also held out, src/swap_split.py) counts.
    ap.add_argument("--comm_penalty", type=float, default=0.0,
                    help="lambda: add lambda * symmetric KL between the predictions for (a, b) and (b, a) on training pairs "
                         "(a commutativity loss, as in Hwang & Park 2026)")
    ap.add_argument("--output_fourier_penalty", type=float, default=0.0,
                    help="nu: add nu * (share of the OUTPUT scores' power in their top --fourier_k frequencies, over all "
                         "input pairs; inputs only, no labels) to the loss. The output cannot be rerouted around, so this "
                         "tests whether a FEW-frequency solution is necessary. Z_p only")
    ap.add_argument("--neuron_fourier_penalty", type=float, default=0.0,
                    help="nu: same, for the hidden neurons' activity over all input pairs (transformer or MLP, Z_p only)")
    ap.add_argument("--embed_freqs", default=None,
                    help="comma-separated Fourier frequencies, e.g. 5,18,27,48,11: the number embeddings may use ONLY these "
                         "(plus the constant), from the first step. Z_p only. Tests whether a network handed the circuit's "
                         "frequencies trains to the circuit, and how fast")
    ap.add_argument("--embed_subspace_dim", type=int, default=None,
                    help="CONTROL for --embed_freqs: allow the constant plus (dim - 1) random directions instead of "
                         "frequencies (5 frequencies = dim 11). Seed: --embed_subspace_seed (default 200 + --seed)")
    ap.add_argument("--embed_subspace_seed", type=int, default=None)
    ap.add_argument("--restrict", default=None, choices=["hard", "soft", "fdrop", "gate"],
                    help="how the allowed set is imposed (default hard when an allowed set is given). hard: projection; "
                         "soft: penalty nu * share outside; fdrop: Fourier dropout of non-allowed frequencies (prob p); "
                         "gate: neurons not tuned to an allowed frequency dropped with prob p (labels from the current net)")
    ap.add_argument("--restrict_readout", action="store_true", help="hard mode: also project the unembedding (answers)")
    ap.add_argument("--restrict_strength", type=float, default=None, help="nu for soft, dropout probability p for fdrop / gate")
    ap.add_argument("--gate_cutoff", type=float, default=0.5,
                    help="gate: a neuron counts as tuned when one frequency explains at least this share of its activity")
    ap.add_argument("--gate_every", type=int, default=500, help="gate: re-label neurons every this many steps")
    ap.add_argument("--restrict_until", type=int, default=None, help="switch the restriction off at this step ('early only')")
    ap.add_argument("--op_token", default=None, choices=["plus", "mixed"],
                    help="Nov 20: inputs 'a op b ='. plus: only a + b (the '+' token is constant); mixed: a + b and a - b")
    ap.add_argument("--fixed_embed_freqs", default=None,
                    help="Nov 20: number embeddings SET to cos/sin waves of these frequencies (2 per frequency), mixed into all "
                         "d dimensions by a fixed random rotation (seed 300 + --seed), and FROZEN (restored after every step)")
    ap.add_argument("--init_from", default=None,
                    help="path to a saved checkpoint (runs/<name>/ckpt_<step>.pt) to start from instead of random weights. "
                         "Use the same --seed, --train_frac and model sizes as that run so the train/test split matches")
    ap.add_argument("--save_opt_at", type=int, default=None,
                    help="Nov 30 (POST-FREEZE, check 32): also save the AdamW state as opt_<step>.pt at this checkpoint step")
    ap.add_argument("--init_opt_from", default=None,
                    help="Nov 30 (POST-FREEZE, check 32): with --init_from, continue this saved AdamW state instead of a fresh one "
                         "(use the same --lr / --wd as the source run)")
    ap.add_argument("--output_fourier_until", type=int, default=None,
                    help="apply the output penalty only for steps < this, then train normally")
    ap.add_argument("--d_model", type=int, default=128, help="transformer width")
    ap.add_argument("--n_heads", type=int, default=4, help="transformer attention heads")
    ap.add_argument("--d_mlp", type=int, default=None, help="transformer MLP width (default 4 x d_model)")
    ap.add_argument("--n_layers", type=int, default=1, help="transformer blocks")
    ap.add_argument("--d_embed", type=int, default=128, help="MLP model: embedding size")
    ap.add_argument("--d_hidden", type=int, default=512, help="MLP model: hidden layer width")
    ap.add_argument("--shuffle_labels", action="store_true", help="control: permute training labels so no rule exists to learn")
    args = ap.parse_args()

    if args.d_mlp is None:
        args.d_mlp = 4 * args.d_model
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    out = os.path.join(os.path.dirname(__file__), "..", "runs", args.name); os.makedirs(out, exist_ok=True)
    try:                                          # which version of the code made this run
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=os.path.dirname(os.path.abspath(__file__)),
                                capture_output=True, text=True).stdout.strip() or None
    except OSError:
        commit = None
    try:                                          # files changed since that commit (rule R9: a dirty tree is not one version)
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "src", "scripts"], cwd=os.path.dirname(os.path.abspath(__file__)),
                               capture_output=True, text=True).stdout.split("\n")
        dirty = sorted(l[3:] for l in dirty if l.strip())
    except OSError:
        dirty = None
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump({**vars(args), "git_commit": commit, "git_dirty": dirty}, f, indent=2)

    G = make_group(args.group, args.p)
    if args.op_token:
        if args.group != "zp" or args.model != "transformer": raise SystemExit("--op_token: zp transformer only")
        D = make_op_dataset(G.n, args.op_token, args.train_frac, args.seed)
    else:
        D = make_dataset(G, args.train_frac, args.seed)
    if args.shuffle_labels:
        D["y_train"] = D["y_train"][torch.randperm(len(D["y_train"]))]
    xtr, ytr, xte, yte = (D[k].to(dev) for k in ["x_train", "y_train", "x_test", "y_test"])
    np.savez(os.path.join(out, "split.npz"), idx_train=D["idx_train"].numpy(), idx_test=D["idx_test"].numpy(),
             **({k: D[k].numpy() for k in ("op_train", "op_test", "pair_train", "pair_test")} if args.op_token else {}))
    # index table for the symmetry penalty: row i = training pair i, column s = the answer at offset s
    if args.op_token:                                      # answers lined up around each pair's correct answer (logging only)
        sym_np = (D["y_train"].numpy()[:, None] + np.arange(G.n)[None, :]) % G.n
    else:
        sym_np = twirl_index(G.table)[D["idx_train"].numpy()]
    if args.sym_target == "random":                          # control: keep column 0, scramble the rest per pair
        rng = np.random.default_rng(1000 + args.seed)
        order = np.argsort(rng.random((sym_np.shape[0], sym_np.shape[1] - 1)), 1)
        sym_np[:, 1:] = np.take_along_axis(sym_np[:, 1:], order, 1)
    elif args.sym_target in ("relabeled", "normalized_relabeled"):   # control: a VALID cyclic symmetry, but on relabeled answers
        assert args.group == "zp", "--sym_target relabeled is defined for --group zp"
        rng = np.random.default_rng(2000 + args.seed); pi = rng.permutation(G.n); pinv = np.argsort(pi)
        c = G.table.ravel()[D["idx_train"].numpy()]                               # the correct answer stays at offset 0
        sym_np = pinv[(pi[c][:, None] + np.arange(G.n)[None, :]) % G.n]
    sym_idx = torch.tensor(sym_np, dtype=torch.long, device=dev)
    sym_fn = {"flat_wrong": flat_wrong_defect, "normalized": normalized_defect, "decisive": decisive_defect, "decisive_abs": decisive_abs_defect, "normalized_relabeled": normalized_defect}.get(args.sym_target, sym_defect)
    basis = fourier_basis(G.n, dev) if args.group in ("zp", "zp_sub", "zp_copy", "zp_lin2") else None
    out_basis = basis
    if args.output_penalty_basis == "random" and basis is not None:          # same shape as the Fourier basis, random planes
        g = torch.Generator().manual_seed(3000 + args.seed); n = G.n
        M = torch.cat([torch.ones(n, 1) / n ** 0.5, torch.randn(n, n - 1, generator=g)], 1)
        Q, _ = torch.linalg.qr(M)                                                 # column 0 = constant, the rest orthonormal
        R = Q[:, 1:].T * (n / 2) ** 0.5                                           # rows scaled like the cos/sin rows
        F_ = (n - 1) // 2
        out_basis = (R[0:2 * F_:2].contiguous().to(dev), R[1:2 * F_:2].contiguous().to(dev))
    a_, b_ = np.divmod(np.arange(G.n * G.n), G.n)
    x_all = torch.tensor(np.stack([a_, b_, np.full(G.n * G.n, G.n)], 1), dtype=torch.long, device=dev)   # inputs only
    if args.op_token:                                      # '+' inputs, for the logged Fourier shares
        x_all = torch.tensor(np.stack([a_, np.full(G.n * G.n, G.n + 1), b_, np.full(G.n * G.n, G.n)], 1), dtype=torch.long, device=dev)
    if (args.fourier_penalty or args.output_fourier_penalty or args.neuron_fourier_penalty) and basis is None:
        raise SystemExit("--fourier_penalty needs --group zp (Fourier frequencies are defined for Z_p)")

    model = make_model(args.model, G.n, {**vars(args), "_training": True}).to(dev)
    R = model.restrict
    fixed_E = None
    if args.fixed_embed_freqs:
        n = G.n; a = torch.arange(n, dtype=torch.float64); cols = []
        for k in [int(v) for v in args.fixed_embed_freqs.split(",")]:
            cols += [torch.cos(2 * np.pi * k * a / n), torch.sin(2 * np.pi * k * a / n)]
        V = torch.stack(cols, 1)                                          # (n, 2K): each row has norm sqrt(K)
        emb_names = ["embed"] if hasattr(model, "embed") else ["embed_a", "embed_b"]     # Nov 24: MLP too
        g = torch.Generator().manual_seed(300 + args.seed); d = getattr(model, emb_names[0]).weight.shape[1]
        Q, _ = torch.linalg.qr(torch.randn(d, V.shape[1], generator=g, dtype=torch.float64))   # (d, 2K) orthonormal columns
        fixed_E = (V @ Q.T * (d / (V.shape[1] / 2)) ** 0.5).float().to(dev)  # row norm sqrt(d), like N(0,1) init rows
        with torch.no_grad():
            for nm in emb_names: getattr(model, nm).weight[:n] = fixed_E
    if R.mode and args.group != "zp":
        raise SystemExit("--embed_freqs / --embed_subspace_dim need --group zp")
    if R.mode in ("fdrop", "gate") and not R.freqs:
        raise SystemExit(f"--restrict {R.mode} needs --embed_freqs (it is defined by frequencies)")
    if R.mode in ("soft", "fdrop", "gate") and not args.restrict_strength:
        raise SystemExit(f"--restrict {R.mode} needs --restrict_strength (nu for soft, p for fdrop / gate)")
    if args.init_from:
        src_cfg = os.path.join(os.path.dirname(os.path.abspath(args.init_from)), "config.json")
        if os.path.exists(src_cfg):                # the split is a function of (group, p, train_frac, seed): refuse a mismatch
            c0 = json.load(open(src_cfg))
            bad = [k for k in ("group", "p", "model", "train_frac", "seed") if c0.get(k) != getattr(args, k)]
            if bad: raise SystemExit(f"--init_from: {bad} differ from the source run, so held-out pairs could have been trained on")
        model.load_state_dict(torch.load(args.init_from, map_location=dev))
    if R.active and R.mode == "hard": project_embeddings(model)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.98))
    if args.init_opt_from:
        if not args.init_from: raise SystemExit("--init_opt_from needs --init_from (the matching network)")
        opt.load_state_dict(torch.load(args.init_opt_from, map_location=dev))
        print(f"continuing optimizer state from {args.init_opt_from}", flush=True)
    ckpts = set(checkpoint_steps(args.steps))

    rows, Ltr, Mtr, Lte, Mte, steps_logged = [], [], [], [], [], []
    t0 = time.time()
    for step in range(args.steps + 1):
        if step in ckpts:
            model.eval()
            ltr, mtr, tr_loss, tr_acc = per_example(model, xtr, ytr)
            lte, mte, te_loss, te_acc = per_example(model, xte, yte)
            with torch.no_grad():
                sd = sym_defect(model(xtr), sym_idx).item()
                fs = topk_fourier_share(model, G.n, basis, args.fourier_k).item() if basis is not None else float("nan")
                os_ = output_topk_share(model, x_all, basis, args.fourier_k).item() if basis is not None else float("nan")
                ns_ = neuron_topk_share(model, x_all, G.n, basis, args.fourier_k).item() if basis is not None else float("nan")
                en = sum(float((getattr(model, k).weight[:G.n] ** 2).sum()) for k in ("embed", "embed_a", "embed_b") if hasattr(model, k))
            rows.append([step, tr_loss, te_loss, tr_acc, te_acc, sd, fs, os_, ns_, en])
            Ltr.append(ltr); Mtr.append(mtr); Lte.append(lte); Mte.append(mte); steps_logged.append(step)
            torch.save(model.state_dict(), os.path.join(out, f"ckpt_{step}.pt"))
            if args.save_opt_at is not None and step == args.save_opt_at:
                torch.save(opt.state_dict(), os.path.join(out, f"opt_{step}.pt"))
            print(f"step {step:6d}  train {tr_loss:.4f}/{tr_acc:.3f}  test {te_loss:.4f}/{te_acc:.3f}  sym-defect {sd:.3f}  top-{args.fourier_k} freq share: embed {fs:.2f} neurons {ns_:.2f} output {os_:.2f}  ({time.time()-t0:.0f}s)", flush=True)
            model.train()
        if step == args.steps:
            break
        if args.restrict_until is not None and step == args.restrict_until and R.active:
            R.active = False; print(f"step {step}: restriction switched off", flush=True)
        if R.active and R.mode == "gate" and step % args.gate_every == 0:   # online labels from the CURRENT network
            model.eval(); best, share = neuron_tuning(model, x_all, G.n); model.train()
            allowed = torch.zeros_like(best, dtype=torch.bool)
            for k in R.freqs: allowed |= best == k
            R.untuned = ~(allowed & (share >= args.gate_cutoff))
            if step % (10 * args.gate_every) == 0:
                print(f"step {step}: gate - {int((~R.untuned).sum())} of {len(best)} neurons tuned to an allowed frequency", flush=True)
        # full-batch training (dataset is small), as in Nanda et al.
        logits = model(xtr)
        loss = F.cross_entropy(logits, ytr)
        sym_on = args.sym_until is None or step < args.sym_until
        if args.sym_penalty > 0 and sym_on:
            loss = loss + args.sym_penalty * sym_fn(logits, sym_idx)
        elif args.sym_penalty < 0 and sym_on:
            loss = loss + args.sym_penalty * torch.clamp(sym_fn(logits, sym_idx), max=args.sym_cap)
        if args.fourier_penalty:
            loss = loss + args.fourier_penalty * topk_fourier_share(model, G.n, basis, args.fourier_k)
        if args.output_fourier_penalty and (args.output_fourier_until is None or step < args.output_fourier_until):
            loss = loss + args.output_fourier_penalty * output_topk_share(model, x_all, out_basis, args.fourier_k)
        if args.comm_penalty:
            lp, lq = F.log_softmax(logits, -1), F.log_softmax(model(xtr[:, [1, 0, 2]]), -1)
            kl = 0.5 * ((lp.exp() * (lp - lq)).sum(-1) + (lq.exp() * (lq - lp)).sum(-1)).mean()
            loss = loss + args.comm_penalty * kl
        if args.neuron_fourier_penalty:
            loss = loss + args.neuron_fourier_penalty * neuron_topk_share(model, x_all, G.n, basis, args.fourier_k)
        if R.active and R.mode == "soft":
            loss = loss + args.restrict_strength * outside_share(model)
        opt.zero_grad(); loss.backward(); opt.step()
        if R.active and R.mode == "hard": project_embeddings(model)
        if fixed_E is not None:
            with torch.no_grad():
                for nm in emb_names: getattr(model, nm).weight[: G.n] = fixed_E

    np.savez(os.path.join(out, "metrics.npz"), **dict(zip(["step", "train_loss", "test_loss", "train_acc", "test_acc", "sym_defect_train", "topk_freq_share", "output_topk_share", "neuron_topk_share", "embed_sqnorm"], np.array(rows).T)))
    np.savez(os.path.join(out, "trajectories.npz"), step=np.array(steps_logged),
             loss_train=np.array(Ltr), margin_train=np.array(Mtr), loss_test=np.array(Lte), margin_test=np.array(Mte))


if __name__ == "__main__":
    main()
