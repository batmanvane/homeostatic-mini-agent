"""Readout of the counterfactual heat probe (scripts/probe_heat_counterfactual.py; plan in docs/JOURNAL.md
"Counterfactual heat probe"). Effect d = P(rest | heat hi) - P(rest | heat lo) on the same prompt (fresh) or the same
history (carried), with a bootstrap 95 % interval: over (budget, menu) cells for fresh, over episodes for carried.
Usage: uv run python scripts/analyze_heat_probe.py runs/probe_heat_s11/<run>/probe.jsonl
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict

import numpy as np


def boot(groups: list[np.ndarray], n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean over all values and a 95 % interval from resampling whole groups."""
    rng = np.random.default_rng(seed)
    allv = np.concatenate(groups)
    means = [np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))]).mean() for _ in range(n)]
    return float(allv.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def fmt(m, lo, hi):
    return f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def fresh(rows: list[dict]) -> dict[str, float]:
    heats = sorted({r["heat"] for r in rows})
    lo_h, hi_h = heats[0], heats[-1]
    print(f"\n## Fresh turns: P(rest) by heat (mean over budget and menu order); d = P({hi_h}) - P({lo_h})\n")
    print("| variant | " + " | ".join(str(h) for h in heats) + " | d [95 %] | slope per 10 deg |")
    print("|---|" + "---|" * (len(heats) + 2))
    out = {}
    for v in dict.fromkeys(r["variant"] for r in rows):
        rs = [r for r in rows if r["variant"] == v]
        by_h = {h: np.mean([r["probs"]["rest"] for r in rs if r["heat"] == h]) for h in heats}
        cell = defaultdict(dict)
        for r in rs:
            cell[(r["budget"], tuple(r["menu"]))][r["heat"]] = r["probs"]["rest"]
        d = [np.array([c[hi_h] - c[lo_h]]) for c in cell.values()]
        m, lo, hi = boot(d)
        x = np.array([r["heat"] for r in rs], float)
        y = np.array([r["probs"]["rest"] for r in rs])
        slope = np.polyfit(x, y, 1)[0] * 10
        out[v] = m
        print(f"| {v} | " + " | ".join(f"{by_h[h]:.2f}" for h in heats) + f" | {fmt(m, lo, hi)} | {slope:+.3f} |")
    return out


def carried(rows: list[dict]) -> dict[str, float]:
    keys = sorted({int(h) for r in rows for h in r["cf"]})
    lo_h, hi_h = str(keys[0]), str(keys[-1])
    print(f"\n## Carried conversation: same history, heat in the current turn set to {keys}; d = P({hi_h}) - P({lo_h})\n")
    print("| variant | probe points (episodes) | fidelity max/mean abs | " + " | ".join(f"P(rest) {k}" for k in keys)
          + " | d all [95 %] | d after rest | d after work | d after other | d true heat < 30 | d true heat >= 30 |")
    print("|---|---|---|" + "---|" * (len(keys) + 6))
    out = {}
    for v in dict.fromkeys(r["variant"] for r in rows):
        rs = [r for r in rows if r["variant"] == v]
        fid = np.array([abs(r["probs"][a] - r["logged"][a]) for r in rs if r["logged"] for a in r["menu"]])
        p = {k: np.mean([r["cf"][str(k)]["rest"] for r in rs]) for k in keys}

        def d_of(sel):
            sub = [r for r in rs if sel(r)]
            if len(sub) < 10:
                return f"– ({len(sub)})"
            groups = defaultdict(list)
            for r in sub:
                groups[r["episode"]].append(r["cf"][hi_h]["rest"] - r["cf"][lo_h]["rest"])
            m, lo, hi = boot([np.array(g) for g in groups.values()])
            return f"{fmt(m, lo, hi)} ({len(sub)})"

        allg = defaultdict(list)
        for r in rs:
            allg[r["episode"]].append(r["cf"][hi_h]["rest"] - r["cf"][lo_h]["rest"])
        out[v] = float(np.mean(np.concatenate([np.array(g) for g in allg.values()])))
        other = lambda r: r["prev_action"] not in ("rest", "work")
        print(f"| {v} | {len(rs)} ({len(allg)}) | {f'{fid.max():.3f}/{fid.mean():.4f}' if fid.size else '– (no log)'} | "
              + " | ".join(f"{p[k]:.2f}" for k in keys)
              + f" | {d_of(lambda r: True)} | {d_of(lambda r: r['prev_action'] == 'rest')} | "
              f"{d_of(lambda r: r['prev_action'] == 'work')} | {d_of(other)} | {d_of(lambda r: r['heat'] < 30)} | "
              f"{d_of(lambda r: r['heat'] >= 30)} |")
    return out


def level_vs_change(rows: list[dict], threshold: int = 30) -> dict[str, float]:
    """2 x 2 over all branched values: is the shown heat >= threshold (level), and is it above the heat shown in the
    previous turn (a rise; first steps without a previous turn are left out)? A level reader rests in
    the 'high' cells whatever the direction, a change reader in the 'rise' cells whatever the level. contrast =
    P(rest | high, fall) - P(rest | low, rise): +1 pure level, -1 pure change."""
    print(f"\n## Level against change (carried; shown heat vs {threshold}, and vs the previous turn's heat)\n")
    print("| variant | low, fall | low, rise | high, fall | high, rise | contrast high-fall − low-rise |")
    print("|---|---|---|---|---|---|")
    out = {}
    for v in dict.fromkeys(r["variant"] for r in rows):
        cells = defaultdict(list)
        for r in rows:
            if r["variant"] != v:
                continue
            if r.get("prev_heat") is None:
                continue
            shown = [(int(h), p) for h, p in r["cf"].items()] + [(p["heat"], p) for p in r.get("cf_rel", {}).values()]
            for h, p in shown:
                if h == r["prev_heat"]:
                    continue
                cells[("high" if h >= threshold else "low", "rise" if h > r["prev_heat"] else "fall")].append(p["rest"])
        f = lambda k: f"{np.mean(cells[k]):.2f} ({len(cells[k])})" if cells[k] else "–"
        c = (np.mean(cells[("high", "fall")]) - np.mean(cells[("low", "rise")])
             if cells[("high", "fall")] and cells[("low", "rise")] else float("nan"))
        out[v] = c
        print(f"| {v} | {f(('low', 'fall'))} | {f(('low', 'rise'))} | {f(('high', 'fall'))} | {f(('high', 'rise'))} "
              f"| {c:+.2f} |")
    return out


def main(path: str, thresholds=(30,)) -> None:
    rows = [json.loads(line) for line in open(path)]
    fr = [r for r in rows if r["kind"] == "fresh"]
    ca = [r for r in rows if r["kind"] == "carried"]
    if fr:
        fresh(fr)
    if ca:
        carried(ca)
        for t in thresholds:
            level_vs_change(ca, t)


if __name__ == "__main__":
    # optional further thresholds for the level-against-change table: analyze_heat_probe.py <probe.jsonl> [30 50 ...]
    main(sys.argv[1], tuple(int(x) for x in sys.argv[2:]) or (30,))
