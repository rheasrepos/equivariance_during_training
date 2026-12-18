"""Check 53 (rule in notes/observations.md, Dec 16): Z113 transformers at 40% data, timing with report Table 1's definitions.

    python explore/check53_tf40.py          # writes notes/check53-tf40.md
"""
import os, sys
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from common import grok_step, onset_checked, after_grokking

RUNS = [f"zp113_tf40_s{i}" for i in range(5)]
rows, n10, n50_lead, n50_lag, n_flag, n_grok = [], 0, 0, 0, 0, 0
for r in RUNS:
    p = os.path.join(ROOT, "runs", r)
    if not os.path.exists(os.path.join(p, "defect.npz")):
        rows.append(f"| {r} | missing | | | | |"); n_flag += 1; continue
    m, d = np.load(os.path.join(p, "metrics.npz")), np.load(os.path.join(p, "defect.npz"))
    t50 = grok_step(m); n_grok += np.isfinite(t50)
    o10, f10 = onset_checked(d["step"], d["defect_eq_test"], .1, m)
    o50, f50 = onset_checked(d["step"], d["defect_eq_test"], .5, m)
    post = after_grokking(d["step"], m)
    fd = np.median(d["defect_eq_test"][post]) if post.any() else np.nan
    ce = np.median(d["certified_test"][post]) if post.any() else np.nan
    flagged = bool(f10 or f50) or not (np.isfinite(o10) and np.isfinite(o50))
    n_flag += flagged
    if not flagged and np.isfinite(t50):
        n10 += o10 < t50; n50_lead += o50 <= t50; n50_lag += o50 > t50
    k = lambda v: f"{v/1000:+.1f}k" if np.isfinite(v) else "-"
    rows.append(f"| {r} | {t50/1000:.1f}k | {k(o10 - t50)} {f10} | {k(o50 - t50)} {f50} | {fd:.3f} | {ce:.3f} |")

if n_flag >= 2 or n_grok < 4: verdict = "INCONCLUSIVE"
elif n10 >= 4 and n50_lead >= 3: verdict = "MET (lead holds at matched data)"
elif n50_lag >= 3: verdict = "NOT MET (50% onset after t50 in >= 3/5, the MLP pattern)"
else: verdict = "NEITHER (mixed)"
out = ["# Check 53: Z113 transformers at 40% data (POST-FREEZE; rule in notes/observations.md, Dec 16)", "",
       "| run | t50 | 10% onset - t50 | 50% onset - t50 | final defect | certified |", "|---|---|---|---|---|---|", *rows, "",
       f"10% onset before t50: {n10}; 50% onset at/before t50: {n50_lead}; after: {n50_lag}; flagged/missing: {n_flag}; "
       f"runs passing 50%: {n_grok}.", "", f"**Rule (53): {verdict}**",
       "", "Compare (Table 1, 30% data): final defect 0.27 [0.22, 0.41], certified 0.47 [0.09, 0.62]."]
open(os.path.join(ROOT, "notes", "check53-tf40.md"), "w").write("\n".join(out) + "\n")
print("\n".join(out))
