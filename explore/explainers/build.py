"""Build the interactive explainers (four on Dec 8; cloud, paths, answers, neurons added Dec 9, forms from the SDL project) (Dec 8, Rhea's choice of topics and 'repo only'). numpy only.
Reads explore/viz_data/*.json (from explore/export_viz.py) and runs/*/ablation.npz, metrics.npz; inlines compact data
into the four HTML templates so each page opens from the file with no server:
    explore/explainers/twirl.html       the defect: 40 held-out pairs' score patterns lined up by distance from the answer
    explore/explainers/landscape.html   the real 2-D loss landscape with the training path (train vs held-out)
    explore/explainers/circle.html      numbers on a circle; the real embedding forming it over training; a + 2b
    explore/explainers/race.html        rule part vs memorized part of the neurons (ablation.npz), transformer and MLP
Only quantities from the real runs are shown; the fixed camera axes (fitted on the final checkpoint) are labeled hindsight.
Usage: python3 explore/explainers/build.py"""
import base64, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..", ".."); VD = os.path.join(ROOT, "explore", "viz_data")
P = 113


def dec(d):
    return np.frombuffer(base64.b64decode(d["b64"]), dtype=np.int8).astype(np.float64) / 127 * d["scale"]


def load(name): return json.load(open(os.path.join(VD, name + ".json")))


def rt(x, n=4): return float(round(float(x), n))


def inject(template, data, out):
    T = os.path.join(HERE, "templates")
    html = (open(os.path.join(T, template)).read().replace("/*DATA*/", json.dumps(data, separators=(",", ":")))
            .replace("/*CSS*/", open(os.path.join(T, "_shared.css")).read()).replace("/*JS*/", open(os.path.join(T, "_shared.js")).read()))
    open(os.path.join(HERE, out), "w").write(html); print("wrote", os.path.relpath(os.path.join(HERE, out), ROOT), f"({os.path.getsize(os.path.join(HERE, out)) // 1024} KB)")


# ---- twirl: profiles per frame, int8 kept as-is (40 x 113), plus fbar, defect, accuracy, per-pair certificate
def twirl():
    out = {"runs": []}
    for name, label in (("zp113_tf_s0", "transformer, seed 0"), ("zp113_mlp_s0", "MLP, seed 0")):
        d = load(name); fr = []
        for f in d["frames"]:
            Fm = dec(f["prof"]).reshape(40, P); fbar = np.array(f["fbar"]); dev = Fm - fbar
            M = float(fbar[0] - fbar[1:].max()); cert = (dev[:, 1:].max(1) - dev[:, 0] < M) if M > 0 else np.zeros(40, bool)
            fr.append(dict(step=f["step"], acc=rt(f["test_acc"]), tr=rt(f["train_acc"]), defect=rt(f["defect"]), M=rt(M), prof=f["prof"], fbar=[rt(v, 3) for v in fbar],
                           cert=cert.astype(int).tolist(), worst=[rt(v, 3) for v in (dev[:, 1:].max(1) - dev[:, 0])]))
        out["runs"].append(dict(name=name, label=label, swap_seen=d["profiles"]["swap_seen"], a=d["profiles"]["a"], b=d["profiles"]["b"], frames=fr))
    inject("twirl.html", out, "twirl.html")


# ---- landscape: global grid (25 x 25, log loss) + path; local grids per frame
def landscape():
    out = {"runs": []}
    for name, label in (("zp113_tf_s0", "transformer, seed 0"), ("zp113_mlp_s0", "MLP, seed 0")):
        L = json.load(open(os.path.join(VD, name + "_landscape.json"))); g = L["global_"]; d = load(name)
        steps = [f["step"] for f in d["frames"]]; acc = [rt(f["test_acc"]) for f in d["frames"]]; dft = [rt(f["defect"]) for f in d["frames"]]
        out["runs"].append(dict(name=name, label=label, x=[rt(v, 2) for v in g["x"]], y=[rt(v, 2) for v in g["y"]],
                                train=[[rt(v, 3) for v in row] for row in g["grid_train"]], test=[[rt(v, 3) for v in row] for row in g["grid_test"]],
                                path=[[rt(a, 2), rt(b, 2)] for a, b in g["path"]], explained=[rt(v, 3) for v in g["explained"]],
                                steps=steps, acc=acc, defect=dft, train_loss=[rt(l["train"], 5) for l in L["local"]], test_loss=[rt(l["test"], 4) for l in L["local"]]))
    inject("landscape.html", out, "landscape.html")


# ---- circle: the embedding layer (113 x 3) per frame, in the fixed camera basis (hindsight), + key freqs + accuracy
def circle():
    out = {"runs": []}
    for name, label in (("zp113_tf_s0", "transformer, seed 0"), ("zp113_mlp_s0", "MLP, seed 0")):
        d = load(name); fr = []
        for f in d["frames"]:
            E = dec(f["layers"][0]).reshape(P, 3)
            fr.append(dict(step=f["step"], acc=rt(f["test_acc"]), tr=rt(f["train_acc"]), defect=rt(f["defect"]), share=rt(f["layers"][0]["share"], 3),
                           xy=[[rt(v, 3) for v in row] for row in E[:, :2]], top=int(np.argmax(f["freq_power"])) + 1,
                           fp=[rt(v, 4) for v in f["freq_power"]]))
        out["runs"].append(dict(name=name, label=label, key_freqs=d["key_freqs"], frames=fr))
    inject("circle.html", out, "circle.html")


# ---- race: ablation.npz for 5 seeds x 2 architectures
def race():
    out = {"archs": []}
    for arch, fam in (("transformer", "zp113_tf"), ("MLP", "zp113_mlp")):
        seeds = []
        for i in range(5):
            r = os.path.join(ROOT, "runs", f"{fam}_s{i}"); A = np.load(os.path.join(r, "ablation.npz")); m = np.load(os.path.join(r, "metrics.npz"))
            k = np.flatnonzero(m["test_acc"] > 0.5); t50 = int(m["step"][k[0]]) if len(k) else None
            keep = A["step"] >= 0
            seeds.append(dict(seed=i, t50=t50, step=A["step"][keep].astype(int).tolist(),
                              **{f"{nm}_{sp}": [rt(v, 3) for v in A[f"{nm}_{sp}_acc"][keep]] for nm in ("full", "key_only", "rest_only") for sp in ("train", "test")},
                              keyfrac=[rt(v, 3) for v in A["neuron_key_frac"][keep]]))
        out["archs"].append(dict(arch=arch, seeds=seeds))
    inject("race.html", out, "race.html")


# ======== Dec 9: forms borrowed from the SDL project's blog widgets (observations check 52); our data only ========
RUNS2 = (("zp113_tf_s0", "transformer, seed 0"), ("zp113_mlp_s0", "MLP, seed 0"))
def npz(run, f): return dict(np.load(os.path.join(ROOT, "runs", run, f)))
def t50_of(m):
    k = np.flatnonzero(np.asarray(m["test_acc"]) > 0.5); return int(m["step"][k[0]]) if len(k) else None


# ---- cloud: embedding layer (113 x 3, fixed hindsight basis) per export_viz frame, rescaled per frame
def cloud():
    out = {"runs": []}
    for name, label in RUNS2:
        d = load(name); fr = []; lim = []
        Es = [dec(f["layers"][0]).reshape(P, 3) for f in d["frames"]]
        lim = np.array([max(float(np.abs(E).max()), 1e-12) for E in Es])
        for f, E, l in zip(d["frames"], Es, lim):
            fr.append(dict(step=f["step"], acc=rt(f["test_acc"]), defect=rt(f["defect"]), share=rt(f["layers"][0]["share"], 3),
                           zoom=rt(lim.max() / l, 2), X=[[rt(v / l, 3) for v in row] for row in E]))
        out["runs"].append(dict(name=name, label=label, k=int(d["key_freqs"][0]), t50=t50_of(npz(name, "metrics.npz")), frames=fr))
    inject("cloud.html", out, "cloud.html")


# ---- paths: training loss, defect, held-out accuracy for 5 + 5 seeds, time as step / t50
def paths():
    import sys; sys.path.insert(0, os.path.join(ROOT, "src")); from common import median_seed
    fam = {"transformer": ["zp113_tf_s0", "zp113_tf_s1", "zp113_tf_s2", "zp113_tf_s3_40k", "zp113_tf_s4"],
           "MLP": [f"zp113_mlp_s{i}" for i in range(5)]}
    runs = []; allv = []; fmax = 0
    for arch, names in fam.items():
        rep = median_seed(names)
        for r in names:
            m, D = npz(r, "metrics.npz"), npz(r, "defect.npz"); t50 = t50_of(m); s = D["step"].astype(float); k = s >= 100
            tr = np.interp(s[k], m["step"], m["train_loss"]); acc = np.interp(s[k], m["step"], m["test_acc"]); f = s[k] / t50
            fmax = max(fmax, float(f[-1])); allv += list(tr)
            runs.append(dict(arch=arch, name=r, rep=r == rep, f=[rt(v, 3) for v in f], tr=[float(f"{v:.3g}") for v in tr],
                             d=[rt(min(v, 1.1), 3) for v in D["defect_eq_test"][k]], acc=[rt(v, 3) for v in acc]))
    allv = np.array(allv); allv = allv[allv > 0]
    inject("paths.html", dict(runs=runs, lo=float(np.log10(allv.min())), hi=float(np.log10(allv.max())), fmax=rt(min(fmax, 4.0), 2)), "paths.html")


def widgets(name):
    f = os.path.join(VD, name + "_widgets.npz")
    if not os.path.exists(f): print(f"  skip: {os.path.relpath(f, ROOT)} missing; run  python explore/export_widgets.py"); return None
    return dict(np.load(f))


# ---- answers: every pair right/wrong and certified/not per checkpoint (export_widgets.py)
def answers():
    out = {"runs": []}
    for name, label in RUNS2:
        W = widgets(name)
        if W is None: return
        kind = W["kind"]; held = kind > 0
        out["runs"].append(dict(name=name, label=label, p=int(W["p"]), steps=W["step"].tolist(), t50=None if not np.isfinite(W["t50"]) else int(W["t50"]),
            kind=base64.b64encode(kind.astype(np.uint8).tobytes()).decode(),
            correct=[base64.b64encode(np.packbits(c).tobytes()).decode() for c in W["correct"]],
            cert=[base64.b64encode(np.packbits(c & held).tobytes()).decode() for c in W["cert"]],
            acc=[[rt(c[kind == j].mean(), 4) for c in W["correct"]] for j in (0, 1, 2)],
            certHeld=[rt(c[held].mean(), 4) for c in W["cert"]]))
    inject("answers.html", out, "answers.html")


# ---- neurons: two neurons' activation over all (a, b) per checkpoint (export_widgets.py)
def neurons():
    out = {"runs": []}
    for name, label in RUNS2:
        W = widgets(name)
        if W is None: return
        held = W["kind"] > 0; fr = []
        for t in range(len(W["step"])):
            F_ = W["neuron"][t].astype(np.float64); hi = float(F_.max())
            q = np.round(np.clip(F_, 0, None) / (hi or 1.0) * 255).astype(np.uint8)
            fr.append(dict(step=int(W["step"][t]), hi=rt(hi, 4), acc=rt(W["correct"][t][held].mean(), 4), q=[base64.b64encode(r.tobytes()).decode() for r in q]))
        out["runs"].append(dict(name=name, label=label, p=int(W["p"]), t50=None if not np.isfinite(W["t50"]) else int(W["t50"]),
                                labels=[f"neuron {int(i)}: {str(r)}" for i, r in zip(W["neuron_idx"], W["neuron_rules"])], frames=fr))
    inject("neurons.html", out, "neurons.html")


if __name__ == "__main__":
    twirl(); landscape(); circle(); race(); cloud(); paths(); answers(); neurons()
