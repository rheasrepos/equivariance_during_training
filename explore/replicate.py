"""EXPLORATORY helper (Nov 25): turn a single observation into a count.

Given any run name, finds its sibling seeds (same name, other _s<i>) and a control that should NOT show a learning
effect (the shuffled-label run for the plain transformer; none otherwise unless given), applies a measure to each, and
reports per-run values plus "k / n seeds" for a rule written BEFORE looking at the other seeds. The seed where the
observation was first noticed is reported but NOT counted (it cannot replicate itself).

Use from Python:
    from replicate import siblings, check
    check("zp113_tf_s0", measure, rule, "MLP-output collapse before grokking")   # measure(run_name) -> number or None
Command line:
    python explore/replicate.py zp113_tf_s0          lists the siblings and the control it would use
Log every observation in notes/observations.md: date, run, what was seen, the rule, then the count.
"""
import glob, os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from common import ROOT

CONTROLS = {r"^zp113_tf_s\d+$": "zp113_tf_s0_shuf"}       # pattern of the run -> control run


def _done(name):
    return os.path.exists(os.path.join(ROOT, "runs", name, "metrics.npz"))


def siblings(name):
    m = re.match(r"^(.*_s)(\d+)$", name)
    if not m: return [name]
    pat = re.compile("^" + re.escape(m.group(1)) + r"\d+$")
    found = [os.path.basename(p) for p in glob.glob(os.path.join(ROOT, "runs", m.group(1) + "*"))]
    return sorted((n for n in found if pat.match(n) and _done(n)), key=lambda n: int(n.rsplit("_s", 1)[1]))


def control(name, given=None):
    if given: return given
    for pat, c in CONTROLS.items():
        if re.match(pat, name) and _done(c): return c
    return None


def check(found_in, measure, rule, label, control_run=None):
    """measure(run) -> value (None if undefined); rule(value) -> bool. Prints and returns the count."""
    sib = siblings(found_in); ctrl = control(found_in, control_run)
    print(f"== {label}\n   noticed in {found_in}; siblings: {', '.join(sib)}; control: {ctrl or 'none'}")
    vals = {n: measure(n) for n in sib}
    for n, v in vals.items():
        print(f"   {n}: {v}  rule {'met' if v is not None and rule(v) else 'not met'}{'  (discovery seed, not counted)' if n == found_in else ''}")
    others = [n for n in sib if n != found_in]
    k = sum(1 for n in others if vals[n] is not None and rule(vals[n]))
    cv = measure(ctrl) if ctrl else None
    print(f"   replication: {k} / {len(others)} other seeds"
          + (f"; control {ctrl}: {cv}, rule {'MET (the effect is not specific)' if cv is not None and rule(cv) else 'not met'}" if ctrl else ""))
    return dict(k=k, n=len(others), values=vals, control=(ctrl, cv))


if __name__ == "__main__":
    for n in sys.argv[1:]:
        print(n, "-> siblings:", siblings(n), "| control:", control(n))
