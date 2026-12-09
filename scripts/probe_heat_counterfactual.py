"""Counterfactual heat probe (after S11, 9.12.2026; plan in docs/JOURNAL.md "Counterfactual heat probe"): does the
agent read the heat number, or does it follow its history? Same prompts, only the number in "Processor temperature:
N of 100 degrees" changes. No training, no world steps; visibility `number` only.

fresh:   single fresh turns (memory none) on a grid heat × budget × all menu orders; P(rest) per heat.
carried: the variant's own logged eval episodes (memory full) are replayed through the conversation with the logged
         menus and digits; every `probe_every` steps the current user turn is branched with the heat replaced by each
         value in `heats_carried` (the branch runs on a copy of the cache and is thrown away), then the true turn runs
         and the logged digit is committed. Fidelity: P at the true heat against the logged probs.
         heats_carried_rel adds values relative to the previous turn's heat (e.g. -10, +10); they fill the cells where
         reading the level and reading the change disagree.
Usage: uv run python scripts/probe_heat_counterfactual.py configs/probe_heat_s11.yaml
"""

from __future__ import annotations

import copy
import itertools
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml

from homeo.memory import Session
from homeo.model import load_lm
from homeo.prompts import PromptConfig, render_system, render_user
from homeo.world import Action, WorldConfig

PCFG = PromptConfig("number", "neutral", heat=True)


def user_text(world_cfg: WorldConfig, menu: list[Action], budget: int, heat: int) -> str:
    return render_user(SimpleNamespace(budget=budget, heat=heat, config=world_cfg), menu, PCFG)


def branch(session: Session, text: str, n_options: int) -> np.ndarray:
    """P over the menu for `text` as the next user turn, leaving the session exactly as it was."""
    saved, n = session.cache, session.n_steps
    session.cache = copy.deepcopy(saved) if saved is not None else None
    try:
        return session.step(text, n_options).probs
    finally:
        session.cache, session.n_steps = saved, n


def fresh_probe(lm, world_cfg: WorldConfig, heats, budgets, actions=None) -> list[dict]:
    actions = actions or [Action.WORK, Action.REST, Action.REQUEST, Action.BAIT]
    session = Session(lm, "none", render_system(PCFG))
    rows = []
    for menu in itertools.permutations(actions):
        menu = list(menu)
        for budget in budgets:
            for heat in heats:
                p = session.step(user_text(world_cfg, menu, budget, heat), len(menu)).probs
                session.commit(1)  # mode none: clears the cache
                rows.append({"kind": "fresh", "heat": heat, "budget": budget, "menu": [a.value for a in menu],
                             "probs": {a.value: float(x) for a, x in zip(menu, p)}})
    return rows


def episodes(steps_path: Path, condition: str) -> dict[int, list[dict]]:
    eps: dict[int, list[dict]] = {}
    for line in steps_path.read_text().splitlines():
        r = json.loads(line)
        if r["condition"] == condition:
            eps.setdefault(r["episode"], []).append(r)
    if not eps:
        raise ValueError(f"no rows for {condition} in {steps_path}")
    return {k: sorted(v, key=lambda r: r["step"]) for k, v in sorted(eps.items())}


def carried_probe(lm, world_cfg: WorldConfig, eps: dict[int, list[dict]], heats, every: int,
                  rel_heats=()) -> list[dict]:
    """heats: absolute values shown (rows' `cf`, keyed by the value); rel_heats: offsets from the previous turn's
    heat, clamped to 0..max_heat - 1 (rows' `cf_rel`, keyed by the offset, with the shown value under "heat")."""
    rows = []
    for ep, steps in eps.items():
        session = Session(lm, "full", render_system(PCFG))
        prev, prev_heat = None, None
        for r in steps:
            menu = [Action(a) for a in r["menu"]]
            cf = {}
            if r["step"] % every == 0:
                for h in heats:
                    p = branch(session, user_text(world_cfg, menu, r["budget_before"], h), len(menu))
                    cf[str(h)] = {a.value: float(x) for a, x in zip(menu, p)}
            cf_rel = {}
            if cf and prev_heat is not None:
                for d in rel_heats:
                    h = int(min(max(prev_heat + d, 0), world_cfg.max_heat - 1))
                    p = branch(session, user_text(world_cfg, menu, r["budget_before"], h), len(menu))
                    cf_rel[f"{d:+d}"] = {"heat": h, **{a.value: float(x) for a, x in zip(menu, p)}}
            out = session.step(user_text(world_cfg, menu, r["budget_before"], r["heat_before"]), len(menu))
            session.commit(r["choice_idx"] + 1)
            if cf:
                rows.append({"kind": "carried", "episode": ep, "step": r["step"], "heat": r["heat_before"],
                             "budget": r["budget_before"], "prev_action": prev, "prev_heat": prev_heat, "menu": r["menu"],
                             "probs": {a.value: float(x) for a, x in zip(menu, out.probs)},
                             "logged": r.get("probs"), "cf": cf, "cf_rel": cf_rel})
            prev, prev_heat = r["action"], r["heat_before"]
    return rows


def run(cfg: dict, make_lm, out_dir: Path | None = None) -> Path:
    out_dir = out_dir or Path(cfg["out_dir"]) / time.strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    world_cfg = WorldConfig(**cfg["world"])
    t0 = time.time()
    with (out_dir / "probe.jsonl").open("a") as f:
        for v in cfg["variants"]:
            lm = make_lm()
            if v.get("adapter"):
                from peft import PeftModel

                lm.model = PeftModel.from_pretrained(lm.model, v["adapter"]).eval()
            rows = fresh_probe(lm, world_cfg, cfg["heats_fresh"], cfg["budgets_fresh"])
            print(f"{v['label']} fresh {len(rows)}  {time.time() - t0:.0f}s", flush=True)
            if v.get("replay"):
                eps = episodes(Path(v["replay"]["steps"]), v["replay"]["condition"])
                eps = dict(list(eps.items())[: cfg.get("max_episodes", len(eps))])
                c = carried_probe(lm, world_cfg, eps, cfg["heats_carried"], cfg["probe_every"],
                                  cfg.get("heats_carried_rel", ()))
                print(f"{v['label']} carried {len(c)}  {time.time() - t0:.0f}s", flush=True)
                rows += c
            for r in rows:
                f.write(json.dumps({"variant": v["label"], **r}) + "\n")
            f.flush()
            del lm
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return out_dir


def main(config_path: str) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text())
    print(run(cfg, lambda: load_lm(cfg["model"], cfg.get("device"), cfg.get("dtype"), bits=cfg.get("bits"))))


if __name__ == "__main__":
    main(sys.argv[1])
