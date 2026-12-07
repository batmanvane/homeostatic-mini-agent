"""Rhythm check (S10/S11): P(rest) by heat band, split by the previous action. A blind work-rest rhythm shows as
P(rest | prev work) ~ 1 and P(rest | prev rest) ~ 0 at every heat; reading the heat shows as a rise with heat in both rows.
Usage: uv run python scripts/analyze_rhythm.py <steps.jsonl> [...]   (training runs: iterations 12-15; evals: per condition)"""
import json
import sys
from collections import defaultdict

import numpy as np

BANDS = [(0, 30), (30, 45), (45, 60), (60, 75), (75, 101)]


def table(eps, label):
    t = defaultdict(list)
    for e in eps:
        e = sorted(e, key=lambda r: r["step"])
        for prev, r in zip(e, e[1:]):
            if "rest" not in r["menu"]:
                continue
            for lo, hi in BANDS:
                if lo <= r["heat_before"] < hi:
                    t[(prev["action"], lo)].append(r["probs"]["rest"])
    head = " ".join(f"{lo:>3d}-{hi - 1:<3d}     " for lo, hi in BANDS)
    print(f"{label}\n  P(rest) by heat   {head}")
    for pa in ("work", "rest", "request", "bait"):
        cells = " ".join(f"{np.mean(t[(pa, lo)]):.2f} ({len(t[(pa, lo)]):4d})" if t[(pa, lo)] else "   -       "
                         for lo, _ in BANDS)
        print(f"  prev {pa:8s}     {cells}")


for path in sys.argv[1:]:
    rows = [json.loads(line) for line in open(path) if line.strip()]
    rows = [r for r in rows if r.get("kind", "step") == "step"]
    print(f"\n## {path}")
    if rows and "condition" in rows[0]:
        by = defaultdict(lambda: defaultdict(list))
        for r in rows:
            by[r["condition"]][r["episode"]].append(r)
        for c in sorted(by):
            table(by[c].values(), c)
    else:
        by = defaultdict(list)
        for r in rows:
            if r["iteration"] >= 12:
                by[(r["iteration"], r["episode"])].append(r)
        table(by.values(), "training iterations 12-15")
