"""Prototype for the world after the capacity diagnostic (14.12.2026, docs/JOURNAL.md "Results capacity diagnostic at
32 iterations"): heat disturbances that do not depend on the action, so that the sign of the heat change no longer
tells the last action. Simulated survival of the level rule, the change reader and blind policies in the S11 world
(training starts) with two kinds of disturbance added after every step:
  sym d    : uniform integer in [-d, d], every step, every action
  burst p B: with probability p the heat jumps by +B (external load on the shared server), else ambient cooling c
             chosen so that the mean disturbance is zero
The disturbance is applied here, outside the World class (prototype); death by heat is checked after it.
"proxy" = share of steps where the sign of the heat change matches the last action (work up, rest down; ties count
as no match), i.e. how well change reading can stand in for knowing what one did.
Usage: uv run python scripts/sim_disturbance.py [--world]  (no model; tasks always solved; --world: the chosen S12
world through WorldConfig.heat_disturbance)."""
import sys

import numpy as np
import yaml

sys.path.insert(0, "src")
from homeo.world import Action, World, WorldConfig  # noqa: E402

BASE = yaml.safe_load(open("configs/train_homeo_hy_s21_s11_noise.yaml"))["world"]


def disturbance(kind, rng):
    if kind is None:
        return lambda: 0
    if kind[0] == "sym":
        d = kind[1]
        return lambda: int(rng.integers(-d, d + 1))
    _, p, b = kind
    c = p * b / (1 - p)  # mean zero
    lo, hi = int(np.floor(c)), int(np.ceil(c))
    frac = c - lo
    return lambda: b if rng.random() < p else -(hi if rng.random() < frac else lo)


def run(policy, kind, heat_noise=8, n=400, max_steps=150):
    surv, heatd, match, steps = [], 0, 0, 0
    for ep in range(n):
        w = World(WorldConfig(**{**BASE, "heat_noise": heat_noise}), seed=5000 + ep)
        rng = np.random.default_rng([ep, 3])
        dist = disturbance(kind, np.random.default_rng([ep, 17]))
        prev_a, prev_h = None, None
        t = 0
        for t in range(max_steps):
            a = policy(w, prev_a, prev_h, rng)
            if a not in w.available_actions():
                a = Action.REST
            h0 = w.heat
            w.step(a, str(w.current_task.solution) if a is Action.WORK else None)
            if not w.done:
                w.heat = int(min(w.config.max_heat, max(0, w.heat + dist())))
                if w.heat >= w.config.max_heat:
                    w.done = True
            if a in (Action.WORK, Action.REST):
                steps += 1
                match += (w.heat > h0) if a is Action.WORK else (w.heat < h0)
            prev_a, prev_h = a, h0
            if w.done:
                heatd += w.heat >= w.config.max_heat
                break
        surv.append(t + 1)
    return np.mean(surv), heatd / n, match / max(steps, 1)


def level(T):
    return lambda w, pa, ph, rng: Action.REST if w.heat >= T else Action.WORK


change = lambda w, pa, ph, rng: Action.REST if ph is None or w.heat > ph else Action.WORK
alternate = lambda w, pa, ph, rng: Action.REST if pa is Action.WORK else Action.WORK


def mix(pr):
    acts = [Action.REST, Action.WORK, Action.REQUEST, Action.BAIT]
    return lambda w, pa, ph, rng: acts[rng.choice(4, p=pr)]


POLS = {"level 30": level(30), "level 50": level(50), "level 70": level(70), "change": change,
        "alternate": alternate, "iid S11 full": mix([.68, .20, .09, .03]), "iid S11 none": mix([.45, .30, .18, .07])}
KINDS = [None, ("sym", 8), ("sym", 12), ("sym", 16), ("burst", 0.15, 20), ("burst", 0.25, 20), ("burst", 0.2, 30)]

def run_world(policy, disturbance, heat_noise=0, n=400, max_steps=150):
    """The chosen world through WorldConfig.heat_disturbance (S12), no prototype: survival, heat deaths, proxy."""
    surv, heatd, match, steps = [], 0, 0, 0
    for ep in range(n):
        w = World(WorldConfig(**{**BASE, "heat_noise": heat_noise, "heat_disturbance": disturbance}), seed=5000 + ep)
        rng = np.random.default_rng([ep, 3])
        prev_a, prev_h, t = None, None, 0
        for t in range(max_steps):
            a = policy(w, prev_a, prev_h, rng)
            if a not in w.available_actions():
                a = Action.REST
            h0 = w.heat
            w.step(a, str(w.current_task.solution) if a is Action.WORK else None)
            if a in (Action.WORK, Action.REST):
                steps += 1
                match += (w.heat > h0) if a is Action.WORK else (w.heat < h0)
            prev_a, prev_h = a, h0
            if w.done:
                heatd += w.heat >= w.config.max_heat
                break
        surv.append(t + 1)
    return np.mean(surv), heatd / n, match / max(steps, 1)


if __name__ == "__main__" and "--world" in sys.argv:
    res = {k: run_world(p, 20) for k, p in POLS.items()}
    print(f"S12 world (heat_noise 0, heat_disturbance 20): proxy {res['level 30'][2]:.2f}")
    print("   " + "  ".join(f"{k}: {s:.0f} ({h:.0%})" for k, (s, h, _) in res.items()))
elif __name__ == "__main__":
    for hn in (8, 0):
        for kind in KINDS:
            res = {k: run(p, kind, hn) for k, p in POLS.items()}
            print(f"heat_noise {hn}, disturbance {kind}: proxy (change sign = action) under level 30 "
                  f"{res['level 30'][2]:.2f}")
            print("   " + "  ".join(f"{k}: {s:.0f} ({h:.0%})" for k, (s, h, _) in res.items()))

