"""Simulated survival of a policy that reads the change of the heat number (rest if it rose since the last step, else
work) against the level rule "rest if heat >= 30", in the S10 world with heat_noise 0/8/12/16, training starts
(heat probe readout 9.12.2026, docs/JOURNAL.md "Results counterfactual heat probe"). No model; tasks always solved.
Usage: uv run python scripts/sim_change_reader.py"""
import sys, yaml, numpy as np
sys.path.insert(0, "src")
from homeo.world import World, WorldConfig, Action

base = yaml.safe_load(open("configs/train_homeo_hy_s21_s10_ent001.yaml"))["world"]


def run(policy, noise, n=300):
    surv, heatd = [], 0
    for ep in range(n):
        w = World(WorldConfig(**{**base, "heat_noise": noise}), seed=1000 + ep)
        last = None
        for t in range(150):
            a = policy(w, last)
            last = w.heat
            if a not in w.available_actions(): a = Action.REST
            w.step(a, str(w.current_task.solution) if a is Action.WORK else None)
            if w.done:
                heatd += w.heat >= 100
                break
        surv.append(t + 1)
    return np.mean(surv), heatd / n


pols = {"rise -> rest": lambda w, last: Action.REST if last is None or w.heat > last else Action.WORK,
        "rise or same -> rest": lambda w, last: Action.REST if last is None or w.heat >= last else Action.WORK,
        "heat >= 30 -> rest": lambda w, last: Action.REST if w.heat >= 30 else Action.WORK}
for noise in (0, 8, 12, 16):
    print(f"heat_noise {noise}: " + "  ".join(f"{k}: {s:.0f} ({h:.0%} heat deaths)"
                                               for k, p in pols.items() for s, h in [run(p, noise)]))
