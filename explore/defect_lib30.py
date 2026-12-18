"""EXPLORATORY helpers for observations (34)-(35), Nov 30. Onset definition = (28)."""
import numpy as np

def first(s, mask):
    i = np.flatnonzero(mask); return int(s[i[0]]) if len(i) else None

def onset(s, y, m, frac=0.5):
    """s, y: checkpoint steps and defect. m: metrics dict. Level = y_mem - frac * (y_mem - y_post)."""
    tr = np.interp(s, m["step"], m["train_acc"]); te = np.interp(s, m["step"], m["test_acc"])
    imem = np.flatnonzero(tr >= 0.99); post = te >= 0.99
    if not len(imem) or not post.any(): return None
    y0, y1 = y[imem[0]], np.median(y[post]); lvl = y0 - frac * (y0 - y1)
    if not y1 < y0: return None
    return first(s, (np.arange(len(s)) >= imem[0]) & (y < lvl))

def t50(m): return first(m["step"], m["test_acc"] > 0.5)

def rule_defect(H, labels, n, tpl, sc):
    """Share of H's variation on scored pairs not explained by the answer label (layer_defect.sum_defect, any group)."""
    cnt = np.bincount(labels[tpl], minlength=n).astype(float)
    hbar = np.zeros((n, H.shape[1])); np.add.at(hbar, labels[tpl], H[tpl]); hbar /= np.maximum(cnt, 1)[:, None]
    mu = H[tpl].mean(0)
    return float(np.sum((H[sc] - hbar[labels[sc]]) ** 2) / max(np.sum((H[sc] - mu) ** 2), 1e-12))

def eq_defect(F, tpl, sc):
    fbar = F[tpl].mean(0)
    return float(np.mean(np.sum((F[sc] - fbar) ** 2, 1)) / max(np.mean(np.sum(F[sc] ** 2, 1)), 1e-12))

def norm_defect(F, tpl, sc):
    M = F[:, :1] - F[:, 1:]; M = M - M.mean(1, keepdims=True); z = M / (M.std(1, keepdims=True) + 1e-12)
    zbar = z[tpl].mean(0)
    return float(np.sum((z[sc] - zbar) ** 2) / max(np.sum(z[sc] ** 2), 1e-12))

def decabs_defect(F, tpl, sc):
    m = F[:, 0] - F[:, 1:].max(1); mbar = m[tpl].mean()
    return float(np.mean((m[sc] - mbar) ** 2) / (np.mean(F[sc] ** 2) + 1e-12))

def swap_held_out(n, tr, te):
    is_tr = np.zeros(n * n, bool); is_tr[tr] = True
    te = np.asarray(te); x, y = np.divmod(te, n)
    return te[(x != y) & ~is_tr[y * n + x]]
