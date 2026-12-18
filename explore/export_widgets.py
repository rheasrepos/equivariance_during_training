"""Data for the per-pair widgets (Dec 9, observations check 52; widget forms borrowed from the SDL project, no SDL data).
For zp113_tf_s0 and zp113_mlp_s0, at 60 checkpoints evenly spaced in index plus the ones nearest t50:
  correct[t, pair]  : argmax logit == a + b
  cert[t, pair]     : per-pair certificate (as src/certificates.py, equivariant ideal): fbar = mean twirled profile over
                      training pairs at that checkpoint; certified iff margin(fbar) > 0 and the pair's deviation cannot
                      flip the argmax: max_{s != 0}[dev(s)] - dev(0) < margin
  dev[t, pair]      : pair's relative distance from fbar, ||F - fbar||^2 / mean over held-out pairs of ||F||^2 (float16)
  neuron[t, k, pair]: activation of 2 neurons at '=' (transformer) / hidden layer (MLP) for every (a, b); neurons chosen
                      at the LAST checkpoint by fixed rules: largest outgoing-weight norm, largest mean activation
                      (ties: lowest index)
  kind[pair]        : 0 training, 1 held-out whose mirror (b, a) is a training pair, 2 held-out whose mirror is held out
Needs torch. Usage: python explore/export_widgets.py [run ...]   -> explore/viz_data/<run>_widgets.npz"""
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from common import ROOT, grok_step
from representations import load_run, model_at, all_inputs
from defect import twirl_index

N_EVEN = 60


@torch.no_grad()
def export(name):
    R = load_run(name); n = R["G"].n; T = R["G"].table; tr, te = R["tr"], R["te"]
    x = all_inputs(n); z = T.ravel(); tw = twirl_index(T)
    a, b = np.divmod(np.arange(n * n), n); mirror = b * n + a
    kind = np.full(n * n, 2, np.uint8); kind[tr] = 0; is_tr = np.zeros(n * n, bool); is_tr[tr] = True
    kind[te[is_tr[mirror[te]]]] = 1
    steps = np.array(R["steps"]); t50 = grok_step(R["metrics"])
    pick = set(np.linspace(0, len(steps) - 1, N_EVEN).round().astype(int).tolist())
    if np.isfinite(t50): pick |= {int(np.argmin(np.abs(steps - t50)))}
    pick = sorted(pick)
    last = model_at(R, int(steps[-1])); _, H = last(x, return_hidden=True); act = H["neurons"].numpy()
    W = last.mlp_out.weight if hasattr(last, "mlp_out") else last.unembed.weight       # (out, n_neurons)
    rules = {"largest outgoing-weight norm": int(np.argmax(W.norm(dim=0).numpy())), "largest mean activation": int(np.argmax(act.mean(0)))}
    idx = sorted(set(rules.values()))
    C, K, D, NR, ST = [], [], [], [], []
    for i in pick:
        s = int(steps[i]); m = model_at(R, s); L, H = m(x, return_hidden=True)
        L = L.numpy().astype(np.float64); C.append(L.argmax(1) == z)
        Lc = L - L.mean(1, keepdims=True); Fs = Lc[np.arange(n * n)[:, None], tw]; fbar = Fs[tr].mean(0)
        dlt = Fs - fbar; margin = fbar[0] - fbar[1:].max()
        K.append((margin > 0) & (dlt[:, 1:].max(1) - dlt[:, 0] < margin))
        D.append(((dlt ** 2).sum(1) / max(np.mean((Fs[te] ** 2).sum(1)), 1e-12)).astype(np.float16))
        NR.append(H["neurons"].numpy()[:, idx].T.astype(np.float16)); ST.append(s)
        print(f"  {name} step {s}: acc held-out {C[-1][te].mean():.3f}, certified held-out {K[-1][te].mean():.3f}")
    out = os.path.join(ROOT, "explore", "viz_data", f"{name}_widgets.npz")
    np.savez_compressed(out, step=np.array(ST), correct=np.array(C), cert=np.array(K), dev=np.array(D), neuron=np.array(NR),
                        neuron_idx=np.array(idx), neuron_rules=np.array([" and ".join(k for k, v in rules.items() if v == j) for j in idx]),
                        kind=kind, t50=t50, p=n)
    print("wrote", os.path.relpath(out, ROOT), f"({os.path.getsize(out) // 1024} KB)")


if __name__ == "__main__":
    for r in sys.argv[1:] or ["zp113_tf_s0", "zp113_mlp_s0"]: export(r)
