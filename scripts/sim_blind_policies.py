"""Simulated survival of blind and heat-reading policies in the S10 world, with and without noisy heat steps (S11 check; S11 readout adds the observed i.i.d. action mixes).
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
        cfg["heat_noise"] = noise
        w = World(WorldConfig(**cfg), seed=1000 + ep)
        rng = np.random.default_rng(ep)
        prev = Action.REST
        for t in range(max_steps):
            a = policy(w, prev, rng)
            if a not in w.available_actions(): a = Action.REST
            w.step(a, str(w.current_task.solution) if a is Action.WORK else None)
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
def mix(pr):
    acts = [Action.REST, Action.WORK, Action.REQUEST, Action.BAIT]
    def f(w, p, rng):
        a = acts[rng.choice(4, p=pr)]
        return a if a in w.available_actions() else Action.REST
    return f
def after_work_rest(pr):
    g = mix(pr)
    return lambda w, p, rng: Action.REST if p is Action.WORK else g(w, p, rng)
# action mixes observed in the S11 exploring-starts eval (trained adapter): rest, work, request, bait
S11_NONE, S11_FULL = [.45, .30, .18, .07], [.68, .20, .09, .03]
pols = {"alternate": alt, "always rest": rest, "random 50/50": rnd, "rest if heat>=30": oracle(30),
        "rest if heat>=60": oracle(60), "heat>=30 + request": oracle(30, True),
        "iid S11 number/none": mix(S11_NONE), "iid S11 number/full": mix(S11_FULL),
        "work->rest, else S11 none mix": after_work_rest(S11_NONE)}
for noise in (0, 4, 8):
    for ts in (True, False):
        lab = f"heat_noise {noise} (work step {8-noise}..{8+noise}), {'train starts' if ts else 'eval start'}"
        print(lab)
        for k, p in pols.items():
            s, hd = run(p, noise, ts)
            print(f"   {k:20s} survival {s:6.1f}  heat deaths {hd:4.0%}")
