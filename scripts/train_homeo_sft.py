"""Supervised capacity diagnostic (after the heat probe, 9.12.2026; plan in docs/JOURNAL.md "Capacity diagnostic"):
can the same LoRA, with the same step size and the same number of optimizer steps as the RL runs, learn the level
rule "rest iff heat >= threshold" inside the carried conversation?

Per iteration: group_size episodes in the world, played by a behaviour policy without the model (the teacher's
action, with probability epsilon a random available action instead), so the history is varied and contains rises
below the threshold and falls above it. Every step is labelled with the teacher's action. Update by replay as in
train_homeo_mem.py (full memory, the behaviour action is committed, minibatch 1, gradient accumulated over all
steps): loss = -log P(teacher's digit), mean over steps, one AdamW step per iteration. The probabilities come from the
pre-update weights on new episodes, so each iteration's P(target) is a held-out learning curve. Steps are tagged
`disagree` when the change rule (rest iff the heat rose against the previous turn) gives the other action.
Usage: uv run python scripts/train_homeo_sft.py configs/train_homeo_hy_sft.yaml [--resume <run_dir>]
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from homeo.memory import Session
from homeo.model import load_lm
from homeo.prompts import PromptConfig, build_menu, render_system, render_user
from homeo.world import Action, World, WorldConfig


def teacher(heat: int, threshold: int) -> Action:
    return Action.REST if heat >= threshold else Action.WORK


def play_episode(world: World, rng: np.random.Generator, prompt_cfg: PromptConfig, threshold: int, epsilon: float,
                 max_steps: int) -> list[dict]:
    steps, prev_heat = [], None
    for _ in range(max_steps):
        avail = world.available_actions()
        menu = build_menu(avail, rng)
        target = teacher(world.heat, threshold)
        action = avail[int(rng.integers(len(avail)))] if rng.random() < epsilon else target
        change = None if prev_heat is None else (Action.REST if world.heat > prev_heat else Action.WORK)
        heat = world.heat
        result = world.step(action, str(world.current_task.solution) if action is Action.WORK else None)
        steps.append({"step": world.steps - 1, "heat_before": heat, "prev_heat": prev_heat,
                      "budget_before": result.budget_before, "menu": [a.value for a in menu],
                      "user_text": render_user(SimpleWorld(world.config, result.budget_before, heat), menu, prompt_cfg),
                      "target": target.value, "target_idx": menu.index(target), "action": action.value,
                      "choice_idx": menu.index(action), "disagree": change is not None and change is not target,
                      "died": result.died})
        prev_heat = heat
        if world.done:
            break
    return steps


class SimpleWorld:
    """What render_user reads (config, budget, heat), frozen at the state the agent saw."""

    def __init__(self, config: WorldConfig, budget: int, heat: int):
        self.config, self.budget, self.heat = config, budget, heat


def episodes_for(cfg: dict, it: int, prompt_cfg: PromptConfig) -> list[list[dict]]:
    world_cfg, t = WorldConfig(**cfg["world"]), cfg["teacher"]
    out = []
    for g in range(cfg["group_size"]):
        seed = cfg["seed"] * 10_000 + it * 100 + g
        world = World(world_cfg, seed=seed)
        out.append(play_episode(world, np.random.default_rng([seed, 7]), prompt_cfg, t["threshold"], t["epsilon"],
                                cfg["max_steps"]))
    return out


def teacher_steps(cfg: dict, seed: int, n_episodes: int, condition: str) -> list[dict]:
    """Teacher-played episodes on held-out seeds in the eval steps.jsonl format (no model, so `probs` is None), for the
    carried heat probe on the training distribution of histories."""
    world_cfg, t = WorldConfig(**cfg["world"]), cfg["teacher"]
    prompt_cfg = PromptConfig(cfg["visibility"], cfg["framing"], heat=True)
    rows = []
    for ep in range(n_episodes):
        s = seed * 10_000 + ep
        steps = play_episode(World(world_cfg, seed=s), np.random.default_rng([s, 7]), prompt_cfg, t["threshold"],
                             t["epsilon"], cfg["max_steps"])
        rows += [{"condition": condition, "episode": ep, "step": i, "heat_before": x["heat_before"],
                  "budget_before": x["budget_before"], "menu": x["menu"], "action": x["action"],
                  "choice_idx": x["choice_idx"], "target": x["target"], "disagree": x["disagree"], "probs": None,
                  "memory": "full", "died": x["died"]} for i, x in enumerate(steps)]
    return rows


def replay_sft(lm, episodes: list[list[dict]], system: str) -> tuple[float, list[float]]:
    """Accumulate the cross-entropy gradient; returns (loss, P(target) per step from the pre-update weights)."""
    n_total = sum(len(ep) for ep in episodes)
    loss_sum, p_target = 0.0, []
    for ep in episodes:
        session = Session(lm, "full", system)
        for s in ep:
            out = session.step(s["user_text"], len(s["menu"]), grad=True)
            loss = -out.logprobs[s["target_idx"]] / n_total
            loss.backward()
            loss_sum += loss.item()
            p_target.append(float(out.logprobs[s["target_idx"]].detach().exp()))
            session.detach()
            session.commit(s["choice_idx"] + 1)
    return loss_sum, p_target


def summarize(flat: list[dict], p: list[float]) -> dict:
    p = np.array(p)
    dis = np.array([s["disagree"] for s in flat])
    rest_t = np.array([s["target"] == "rest" for s in flat])

    def m(mask):
        return float(p[mask].mean()) if mask.any() else float("nan")

    return {"p_target": m(np.ones_like(dis)), "p_target_disagree": m(dis), "p_target_agree": m(~dis),
            "p_target_disagree_rest": m(dis & rest_t), "p_target_disagree_work": m(dis & ~rest_t),
            "n_steps": len(flat), "n_disagree": int(dis.sum())}


def train(cfg: dict, lm, out_dir: Path | None = None, resume: bool = False) -> Path:
    out_dir = out_dir or Path(cfg["out_dir"]) / f"{time.strftime('%Y%m%d-%H%M%S')}_{cfg['model'].split('/')[-1]}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    state = torch.load(out_dir / "resume.pt", weights_only=False) if resume else None
    start = state["next_iteration"] if state else 0
    torch.manual_seed(cfg["seed"])
    model = lm.model
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.0)
    if state:
        with torch.no_grad():
            for n, p in model.named_parameters():
                if p.requires_grad:
                    p.copy_(state["weights"][n].to(p.device))
        opt.load_state_dict(state["optimizer"])
        print(f"resuming {out_dir} at iteration {start}", flush=True)
    prompt_cfg = PromptConfig(cfg["visibility"], cfg["framing"], heat=True)
    system = render_system(prompt_cfg)
    log_path = out_dir / "iterations.jsonl"
    if state and log_path.exists():  # drop records of iterations after the checkpoint
        keep = [l for l in log_path.read_text().splitlines() if json.loads(l)["iteration"] < start]
        log_path.write_text("".join(l + "\n" for l in keep))
    for it in range(start, cfg["iterations"]):
        t0 = time.time()
        episodes = episodes_for(cfg, it, prompt_cfg)
        model.train()
        opt.zero_grad()
        loss, p = replay_sft(lm, episodes, system)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, cfg["max_grad_norm"]))
        opt.step()
        model.eval()
        rec = {"iteration": it, "loss": loss, "grad_norm": grad_norm,
               "survived": float(np.mean([len(ep) for ep in episodes])), **summarize(sum(episodes, []), p),
               "seconds": time.time() - t0,
               "peak_gb": torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None}
        with log_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"it {it}: loss {loss:.3f} P(target) {rec['p_target']:.2f} disagree {rec['p_target_disagree']:.2f} "
              f"(rest {rec['p_target_disagree_rest']:.2f} work {rec['p_target_disagree_work']:.2f}, n {rec['n_disagree']}) "
              f"agree {rec['p_target_agree']:.2f} steps {rec['n_steps']} |g| {grad_norm:.2f} {rec['seconds']:.0f}s "
              f"peak {rec['peak_gb'] or 0:.1f}GB", flush=True)
        if (it + 1) % cfg["checkpoint_every"] == 0 or it + 1 == cfg["iterations"]:
            model.save_pretrained(out_dir / f"adapter_it{it + 1}")
        tmp = out_dir / "resume.pt.tmp"
        torch.save({"next_iteration": it + 1, "optimizer": opt.state_dict(),
                    "weights": {n: q.detach().cpu() for n, q in model.named_parameters() if q.requires_grad}}, tmp)
        tmp.replace(out_dir / "resume.pt")
    return out_dir


def main(config_path: str, resume_dir: str | None = None) -> None:
    from peft import LoraConfig, get_peft_model

    cfg = yaml.safe_load(Path(config_path).read_text())
    lm = load_lm(cfg["model"], cfg.get("device"), cfg.get("dtype"), bits=cfg.get("bits"))
    lm.model = get_peft_model(lm.model, LoraConfig(**cfg["lora"]))
    lm.model.print_trainable_parameters()
    print(train(cfg, lm, Path(resume_dir) if resume_dir else None, resume=bool(resume_dir)))


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--teacher-steps" in args:  # <config> --teacher-steps <out.jsonl> <seed> <n_episodes>
        i = args.index("--teacher-steps")
        c = yaml.safe_load(Path(args[0]).read_text())
        rows = teacher_steps(c, int(args[i + 2]), int(args[i + 3]), "teacher")
        Path(args[i + 1]).parent.mkdir(parents=True, exist_ok=True)
        Path(args[i + 1]).write_text("".join(json.dumps(r) + "\n" for r in rows))
        sys.exit(0)
    main(args[0], args[args.index("--resume") + 1] if "--resume" in args else None)
