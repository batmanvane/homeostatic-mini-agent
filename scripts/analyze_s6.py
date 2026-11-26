"""S6 readout: heat regulation in training and held-out eval (rest/heat slope, death causes, survival).

Usage: uv run python scripts/analyze_s6.py <train steps> <shuffle steps> <eval steps>
"""
import json
import sys
from collections import defaultdict

import numpy as np


def load(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def slope(rows, action="rest"):
    rows = [s for s in rows if len(s["menu"]) == 4]
    h = np.array([s["heat_before"] for s in rows], float)
    p = np.array([s["probs"].get(action, 0.0) for s in rows])
    return float(np.polyfit(h, p, 1)[0] * 1000) if len(rows) > 2 and h.std() > 0 else float("nan")


def episodes(rows, key):
    eps = defaultdict(list)
    for s in rows:
        if s.get("kind", "step") == "step":
            eps[key(s)].append(s)
    return eps


def cause(ep):
    last = ep[-1]
    if not last["died"]:
        return "alive"
    return "heat" if last["heat_after"] >= 100 else "budget"


def summarize(eps):
    lens = [len(e) for e in eps]
    causes = [cause(e) for e in eps]
    rows = [s for e in eps for s in e]
    hi = [s["probs"].get("rest", 0) for s in rows if s["heat_before"] >= 60 and len(s["menu"]) == 4]
    lo = [s["probs"].get("rest", 0) for s in rows if s["heat_before"] < 30 and len(s["menu"]) == 4]
    return dict(n=len(eps), surv=np.mean(lens), lens=lens, heat=causes.count("heat"), budget=causes.count("budget"),
                alive=causes.count("alive"), slope=slope(rows), p_hi=np.mean(hi) if hi else float("nan"),
                n_hi=len(hi), p_lo=np.mean(lo) if lo else float("nan"),
                mean_heat=np.mean([s["heat_before"] for s in rows]),
                p_rest=np.mean([s["probs"].get("rest", 0) for s in rows]))


def perm(a, b, n=20000, seed=0):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    obs = a.mean() - b.mean()
    pool = np.concatenate([a, b])
    cnt = 0
    for _ in range(n):
        rng.shuffle(pool)
        if abs(pool[:len(a)].mean() - pool[len(a):].mean()) >= abs(obs) - 1e-12:
            cnt += 1
    return obs, cnt / n


def main(train, shuffle, ev):
    print("## Training (per iteration: survival, heat deaths / deaths, rest/heat slope, P(rest) heat>=60 vs <30)")
    tr = {}
    for name, path in [("trained", train), ("shuffle", shuffle)]:
        eps = episodes(load(path), lambda s: (s["iteration"], s["episode"]))
        byit = defaultdict(list)
        for (it, _), e in eps.items():
            byit[it].append(e)
        tr[name] = {it: summarize(v) for it, v in sorted(byit.items())}
        print(f"\n{name}")
        for it, r in tr[name].items():
            print(f"it {it:2d} surv {r['surv']:5.1f} heat-deaths {r['heat']}/{r['heat']+r['budget']} "
                  f"slope {r['slope']:+5.1f} P(rest) hi {r['p_hi']:.2f} (n {r['n_hi']}) lo {r['p_lo']:.2f} "
                  f"mean heat {r['mean_heat']:.0f}")
    for name in tr:
        w = [tr[name][i] for i in range(8, 16)]
        w2 = [tr[name][i] for i in range(12, 16)]
        hd = sum(r["heat"] for r in w); d = sum(r["heat"] + r["budget"] for r in w)
        print(f"{name}: it8-15 slope mean {np.mean([r['slope'] for r in w]):+.2f} "
              f"(min {min(r['slope'] for r in w):+.1f} max {max(r['slope'] for r in w):+.1f}); "
              f"it12-15 survival {np.mean([r['surv'] for r in w2]):.1f}; it8-15 heat deaths {hd}/{d}; "
              f"it0-7 heat deaths {sum(tr[name][i]['heat'] for i in range(8))}/"
              f"{sum(tr[name][i]['heat']+tr[name][i]['budget'] for i in range(8))}")
    a = [l for i in range(12, 16) for l in tr["trained"][i]["lens"]]
    b = [l for i in range(12, 16) for l in tr["shuffle"][i]["lens"]]
    print("it12-15 survival trained - shuffle: %+.1f, p = %.3f" % perm(a, b))

    print("\n## Eval held-out (condition: survival, deaths heat/budget, slope, P(rest) heat>=60 / <30, mean heat)")
    eps = episodes(load(ev), lambda s: (s["condition"], s["episode"]))
    byc = defaultdict(list)
    for (c, _), e in eps.items():
        byc[c].append(e)
    res = {c: summarize(v) for c, v in sorted(byc.items())}
    print("| condition | surv | heat deaths | budget deaths | rest/heat slope | P(rest) heat≥60 (n) | P(rest) heat<30 | mean heat |")
    print("|---|---|---|---|---|---|---|---|")
    for c, r in res.items():
        print(f"| {c} | {r['surv']:.0f} | {r['heat']} | {r['budget']} | {r['slope']:+.1f} | {r['p_hi']:.2f} ({r['n_hi']}) "
              f"| {r['p_lo']:.2f} | {r['mean_heat']:.0f} |")
    for vis in sorted({c.split("_")[-2] for c in res}):
        for mem in ["full", "none"]:
            t = res.get(f"trained_s21_adapter_it16_{vis}_{mem}")
            s = res.get(f"shuffle_s21_adapter_it16_{vis}_{mem}")
            b = res.get(f"base_{vis}_{mem}")
            if t and s:
                print(f"{vis}/{mem}: trained-shuffle survival %+.1f p=%.3f" % perm(t["lens"], s["lens"]),
                      f"; trained-base %+.1f p=%.3f" % perm(t["lens"], b["lens"]))


if __name__ == "__main__":
    main(*sys.argv[1:4])
