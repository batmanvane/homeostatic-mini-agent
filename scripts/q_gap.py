"""What REINFORCE's advantage can see: Monte Carlo Q(a | state) under a base-like behaviour policy, discounted with
the config's gamma, operator online. For each budget band: Q(request) - Q(work); for each heat band (two needs):
Q(rest) - Q(work). Gap / SD of the returns is the signal-to-noise per sample. A need-reading policy is learnable
when the gap changes sign (or size) across bands. Usage: uv run python scripts/q_gap.py <train config> [work,rest,request,bait behaviour probabilities]"""
import copy, sys, yaml, numpy as np

from homeo.world import World, WorldConfig, Action
from homeo.learn import RewardConfig, step_reward

cfg = yaml.safe_load(open(sys.argv[1])); wc = WorldConfig(**cfg['world']); rc = RewardConfig(**cfg['reward'])
g, H = cfg['gamma'], wc.heat_enabled
A = [Action.WORK, Action.REST, Action.REQUEST, Action.BAIT]
P = [float(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [.57, .18, .18, .07]  # behaviour policy
rng = np.random.default_rng(0)


def pol(w):
    a = A[rng.choice(4, p=P)]
    return a if a in w.available_actions() else Action.WORK


def step(w, a):
    b, h = w.budget, w.heat
    r = w.step(a, str(w.current_task.solution) if a is Action.WORK else None)
    return step_reward(b, w.budget, r.died, rc, r.task_correct if a is Action.WORK else None,
                       h if H else None, w.heat if H else None)


def ret(w, a):
    R, d = step(w, a), g
    while not w.done and w.steps < 150 and d > 1e-3:
        R += d * step(w, pol(w)); d *= g
    return R


bands = lambda x, edges: next((f"<{e}" for e in edges if x < e), f">={edges[-1]}")
qb, qh = {}, {}
for e in range(300):
    w = World(config=wc, seed=1000 + e)
    while not w.done and w.steps < 150:
        if w.operator_online and rng.random() < 0.3:
            kb, kh = bands(w.budget, [30, 50, 70]), bands(w.heat, [30, 50, 70])
            for a in (Action.WORK, Action.REST, Action.REQUEST):
                for _ in range(4):
                    w2 = copy.deepcopy(w); w2.rng = np.random.default_rng(rng.integers(1 << 30))
                    v = ret(w2, a)
                    qb.setdefault(kb, {}).setdefault(a, []).append(v)
                    qh.setdefault(kh, {}).setdefault(a, []).append(v)
        step(w, pol(w))


def show(name, q, a1):
    print(f"{name}: Q({a1.value}) - Q(work)")
    for k in sorted(q, key=lambda s: (s[0] != "<", int(s.lstrip("<>=")))):
        x, y = np.array(q[k][a1]), np.array(q[k][Action.WORK])
        gap, sd = x.mean() - y.mean(), np.concatenate([x, y]).std()
        print(f"  {k:5s} n {len(y):5d}  gap {gap:+.3f}  sd {sd:.3f}  gap/sd {gap / sd:+.3f}")


show("budget", qb, Action.REQUEST)
if H:
    show("heat", qh, Action.REST)
    show("budget", qb, Action.REST)
