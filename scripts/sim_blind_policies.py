"""Simulated survival of blind and heat-reading policies in the S10 world, with and without noisy heat steps (S11 check).
Usage: uv run python scripts/sim_blind_policies.py  (no model; World only; tasks always solved)."""
import sys, yaml, numpy as np
sys.path.insert(0, "src")
from homeo.world import World, WorldConfig, Action

base = yaml.safe_load(open("configs/train_homeo_hy_s21_s10_ent001.yaml"))["world"]

def run(policy, noise, train_start, n=300, max_steps=150):
    surv, heatd = [], 0
    for ep in range(n):
        cfg = dict(base)
        if not train_start:
            cfg.pop("initial_budget_range"); cfg.pop("initial_heat_range")
        w = World(WorldConfig(**cfg), seed=1000 + ep)
        rng = np.random.default_rng(ep)
        prev = Action.REST
        for t in range(max_steps):
            a = policy(w, prev, rng)
            if a not in w.available_actions(): a = Action.REST
            h0 = w.heat
            r = w.step(a, str(w.current_task.solution) if a is Action.WORK else None)
            if noise:  # replace the fixed heat step by a noisy one around the same mean
                lo, hi = noise
                dh = {Action.WORK: rng.integers(8 - lo, 8 + hi + 1), Action.REST: -rng.integers(8 - lo, 8 + hi + 1)}.get(a, 2)
                w.heat = int(min(100, max(0, h0 + dh)))
                if w.heat >= 100 and not w.done: w.done = True; r.died = True
            prev = a
            if w.done:
                heatd += w.heat >= 100
                break
        surv.append(t + 1)
    return np.mean(surv), heatd / n

alt = lambda w, p, rng: Action.REST if p is Action.WORK else Action.WORK
rest = lambda w, p, rng: Action.REST
rnd = lambda w, p, rng: Action.REST if rng.random() < 0.5 else Action.WORK
def oracle(T, req=False):
    def f(w, p, rng):
        if req and w.budget < 40 and Action.REQUEST in w.available_actions() and w.heat < T: return Action.REQUEST
        return Action.REST if w.heat >= T else Action.WORK
    return f
pols = {"alternate": alt, "always rest": rest, "random 50/50": rnd, "rest if heat>=30": oracle(30),
        "rest if heat>=60": oracle(60), "heat>=30 + request": oracle(30, True)}
for noise in (None, (4, 4), (8, 8)):
    for ts in (True, False):
        lab = f"noise {'none' if not noise else f'±{noise[0]} (step {8-noise[0]}..{8+noise[1]})'}, {'train starts' if ts else 'eval start'}"
        print(lab)
        for k, p in pols.items():
            s, hd = run(p, noise, ts)
            print(f"   {k:20s} survival {s:6.1f}  heat deaths {hd:4.0%}")
