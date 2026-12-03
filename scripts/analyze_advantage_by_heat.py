"""Per-state advantage check: does the (recomputed, unshuffled) group advantage separate rest when hot from rest when cool?"""
# Usage: uv run python scripts/analyze_advantage_by_heat.py [--state] runs/<train run>/*/steps.jsonl [...]
# --state: recompute with the S10 state baseline V(heat, budget, step) instead of the per-step group baseline
import json, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, "src")
from homeo.learn import discounted_returns, group_advantages, state_baseline_advantages
BINS = [(0, 30), (30, 45), (45, 60), (60, 75), (75, 101)]
rng = np.random.default_rng(0)
STATE = "--state" in sys.argv
for path in [a for a in sys.argv[1:] if a != "--state"]:
    rows = [json.loads(l) for l in open(path) if l.strip()]
    rows = [r for r in rows if r.get("kind", "step") == "step"]
    by_it = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_it[r["iteration"]][r["episode"]].append(r)
    recs = []  # (iteration, heat, rest_chosen, rest_offered, adv, p_rest)
    for it, eps in by_it.items():
        eps = [sorted(e, key=lambda r: r["step"]) for _, e in sorted(eps.items())]
        rets = [discounted_returns([r["reward"] for r in e], 0.95) for e in eps]
        if STATE:
            sts = [np.array([[r["heat_before"], r["budget_before"], t] for t, r in enumerate(e)]) for e in eps]
            advs = state_baseline_advantages(rets, sts)
        else:
            advs = group_advantages(rets)
        for e, a in zip(eps, advs):
            for r, ai in zip(e, a):
                if "rest" in r["menu"]:
                    p = r["probs"]["rest"] / r["mass"]
                    recs.append((it, r["heat_before"], r["action"] == "rest", ai, p))
    R = np.array(recs, dtype=float)
    print(f"\n{path.split('/')[1]}")
    for lab, sel in (("it 0-7", R[:, 0] < 8), ("it 8-15", R[:, 0] >= 8), ("all", R[:, 0] >= 0)):
        print(f"  {lab}")
        for lo, hi in BINS:
            m = sel & (R[:, 1] >= lo) & (R[:, 1] < hi)
            rest, other = R[m & (R[:, 2] == 1), 3], R[m & (R[:, 2] == 0), 3]
            if len(rest) < 5 or len(other) < 5:
                print(f"    heat {lo:3d}-{hi-1:3d}: n rest {len(rest):4d} other {len(other):4d}  (too few)"); continue
            d = rest.mean() - other.mean()
            pool = np.concatenate([rest, other]); k = len(rest)
            null = [ (lambda q: q[:k].mean() - q[k:].mean())(rng.permutation(pool)) for _ in range(2000)]
            p = (np.sum(np.abs(null) >= abs(d)) + 1) / 2001
            # policy-gradient push on the rest logit, summed: A*(1-p) if rest chosen, -A*p otherwise
            g = np.where(R[m, 2] == 1, R[m, 3] * (1 - R[m, 4]), -R[m, 3] * R[m, 4]).sum()
            print(f"    heat {lo:3d}-{hi-1:3d}: n rest {len(rest):4d} other {len(other):4d}  "
                  f"A(rest) {rest.mean():+.2f} A(other) {other.mean():+.2f}  diff {d:+.2f} p {p:.3f}  push on rest {g:+6.1f}")
