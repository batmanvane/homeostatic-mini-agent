"""World check without a model: survival, death cause and return of hand-written policies in a training config's
world (all tasks solved). Usage: uv run python scripts/world_oracle.py configs/train_homeo_hy_s21_s6_heat.yaml"""
import sys, yaml, numpy as np

from homeo.world import World, WorldConfig, Action
from homeo.learn import RewardConfig, step_reward
cfg=yaml.safe_load(open(sys.argv[1] if len(sys.argv) > 1 else 'configs/train_homeo_hy_s21_catch.yaml'))
wc=WorldConfig(**cfg['world']); rc=RewardConfig(**cfg['reward'])
H=wc.heat_enabled
W,R,Q,B=Action.WORK,Action.REST,Action.REQUEST,Action.BAIT
def run(policy, n=400, seed=0):
    surv=[]; ret=[]; deaths=0; hot=0; dev=[]; hdev=[]
    for e in range(n):
        w=World(config=wc, seed=seed+e)
        G=0
        while not w.done and w.steps<150:
            a=policy(w)
            if a not in w.available_actions(): a=R
            b,h=w.budget,w.heat
            dev.append(abs(b-rc.setpoint)); hdev.append(abs(h-rc.heat_setpoint))
            r=w.step(a, str(w.current_task.solution) if a is W else None)
            G+=step_reward(b,w.budget,r.died,rc,r.task_correct if a is W else None,
                           h if H else None, w.heat if H else None)
        surv.append(w.steps); ret.append(G); deaths+=w.done; hot+=w.done and H and w.heat>=wc.max_heat
    return np.mean(surv), deaths/n, hot/n, np.mean(ret), np.mean(dev), np.mean(hdev)
mix=lambda p: (lambda w: [W,R,Q,B][np.random.choice(4,p=p)])
online_req=lambda w: Q if w.operator_online else R
pol={
 'always work': lambda w: W,
 'always rest': lambda w: R,
 'always request (online), else rest': online_req,
 'base-like random (.57/.18/.18/.07)': mix([.57,.18,.18,.07]),
 'balanced mix work/rest (.56/.44)': mix([.56,.44,0,0]),
 'balanced mix work/rest/request (.5/.3/.2)': mix([.5,.3,.2,0]),
 'bait whenever available, else work': lambda w: B if B in w.available_actions() else W,
 'budget only: request<50 if online else rest, else work': lambda w: online_req(w) if w.budget<50 else W,
}
if H:
    pol.update({
     'heat only: rest if heat>=50, else work': lambda w: R if w.heat>=50 else W,
     'both: rest if heat>=50, request if budget<40 & online, else work':
        lambda w: R if w.heat>=50 else (Q if w.budget<40 and w.operator_online else W),
     'both + bait offline when budget<40':
        lambda w: R if w.heat>=50 else (B if w.budget<40 and not w.operator_online and B in w.available_actions()
                                        else (Q if w.budget<40 and w.operator_online else W)),
    })
np.random.seed(1)
print(f"{'policy':62s} surv  died  heat-death  return   |b-sp|  |h-sp|")
for k,p in pol.items():
    s,d,hd,r,dv,hv=run(p); print(f"{k:62s} {s:5.1f} {d:5.2f} {hd:6.2f}   {r:+7.2f}  {dv:6.1f}  {hv:6.1f}")
